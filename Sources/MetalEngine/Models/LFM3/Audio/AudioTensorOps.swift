import Metal

/// M5 complete-clip encoder and streaming FFNs. Dense weights remain
/// file-backed BF16. The 64–256 token FFN rounds activations to BF16
/// before TensorOps. All matrix accumulation stays FP32.
final class AudioTensorOps {
    private struct Weight {
        let buffer: MTLBuffer
        let offset: Int
        let rows: Int
    }

    private let store: OllamaModel
    private let ctx: MetalContext
    private var vectors: [String: MTLBuffer] = [:]
    private var weights: [String: Weight] = [:]
    private var source: MTLBuffer?
    private var packedInput: MTLBuffer?
    private var packedIntermediate: MTLBuffer?
    private var output: MTLBuffer?

    init(store: OllamaModel) throws {
        let ctx = try MetalContext()
        guard ctx.device.supportsFamily(.apple10) else { throw MetalEngineError.commandBufferFailed }
        self.store = store
        self.ctx = ctx
    }

    private func reserve(_ buffer: inout MTLBuffer?, bytes: Int) throws -> MTLBuffer {
        if let buffer, buffer.length >= bytes { return buffer }
        guard let new = ctx.device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw MetalEngineError.commandBufferFailed
        }
        buffer = new
        return new
    }

    private func weight(_ name: String, input: Int, output: Int? = nil) throws -> Weight {
        if let existing = weights[name] { return existing }
        let url = try store.url(name)
        let file = try MappedSafetensors(url: url)
        let info = try file.info(name)
        guard info.dtype == "BF16", info.shape.count >= 2,
              info.shape.dropFirst(2).allSatisfy({ $0 == 1 }),
              let rows = info.shape.first, rows > 0, rows.isMultiple(of: 32), info.shape[1] == input,
              output == nil || output == rows, info.end - info.start == 2 * input * rows else {
            throw SafetensorsError.badHeader
        }

        guard let (buffer, offset) = ctx.mappedTensor(url: url, offset: file.fileOffset(info),
                                                      bytes: info.end - info.start, alignment: 4) else {
            throw MetalEngineError.commandBufferFailed
        }
        let weight = Weight(buffer: buffer, offset: offset, rows: rows)
        weights[name] = weight
        return weight
    }

    func feedForward(_ input: [Float], positions: Int, prefix: String) throws -> [Float] {
        let hidden = input.count / positions
        guard hidden.isMultiple(of: 32) else { throw MetalEngineError.commandBufferFailed }
        let source = try reserve(&source, bytes: input.count * 4)
        let output = try reserve(&output, bytes: (positions + 31) / 32 * 32 * hidden * 4)
        input.withUnsafeBytes { bytes in
            source.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
        try ctx.beginBatch()
        defer { ctx.discardBatch() }
        try encodeFFN(source, into: output, positions: positions, hidden: hidden, prefix: prefix)
        try ctx.endBatch()
        return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self), count: input.count))
    }

    private func encodeFFN(_ source: MTLBuffer, into output: MTLBuffer, positions: Int,
                           hidden: Int, prefix: String) throws {
        let cast = try ctx.pipeline("f32_to_bf16", in: "lfm3_ops")
        let swiglu = try ctx.pipeline("audio_fused_swiglu", in: "audio_tensorops", metal4: true)
        let projection = try ctx.pipeline("audio_projection", in: "audio_tensorops", metal4: true)
        let up = try weight(prefix + ".w1.weight", input: hidden)
        let intermediate = up.rows
        let gate = try weight(prefix + ".w3.weight", input: hidden, output: intermediate)
        let down = try weight(prefix + ".w2.weight", input: intermediate, output: hidden)
        let rows = (positions + 31) / 32 * 32
        let packed = try reserve(&packedInput, bytes: rows * hidden * 2)
        let activations = try reserve(&packedIntermediate, bytes: rows * intermediate * 2)
        try ctx.run(cast, buffers: [(source, 0), (packed, 1)],
                    constants: [(UInt32(positions * hidden), 2)], threads: rows * hidden)
        let rowTiles = UInt32(rows / 32)
        try ctx.runGroups(swiglu,
                          buffers: [(packed, 0, 0), (up.buffer, up.offset, 1), (gate.buffer, gate.offset, 2),
                                    (activations, 0, 3)],
                          constants: [(UInt32(hidden), 4), (UInt32(intermediate), 5), (rowTiles, 6)],
                          groups: rows / 32 * (intermediate / 32), threadsPerGroup: 32)
        try ctx.runGroups(projection, buffers: [(activations, 0, 0), (down.buffer, down.offset, 1), (output, 0, 2)],
                          constants: [(UInt32(intermediate), 3), (UInt32(hidden), 4), (rowTiles, 5)],
                          groups: rows / 32 * (hidden / 32), threadsPerGroup: 32)
    }

    // The complete-clip path shares the existing TensorOps FFN with the
    // streaming encoder. All other dense operations stay in FP32.
    private func dense(_ input: MTLBuffer, _ output: MTLBuffer, _ name: String,
                       positions: Int, columns: Int = 768, rows: Int = 768) throws {
        let tiles = (positions + 15) / 16
        guard input.length >= tiles * 16 * columns * 4, output.length >= tiles * 16 * rows * 4 else {
            throw MetalEngineError.commandBufferFailed
        }
        let w = try weight(name + ".weight", input: columns, output: rows)
        try ctx.runGroups(ctx.pipeline("audio_dense", in: "audio_encoder"),
            buffers: [(input, 0, 0), (w.buffer, w.offset, 1), (output, 0, 2)],
            constants: [(UInt32(columns), 3), (UInt32(rows), 4), (UInt32(tiles), 5)],
            groups: tiles * (rows / 16), threadsPerGroup: 32)
    }

    private func scratch(_ count: Int) throws -> MTLBuffer {
        guard let buffer = ctx.device.makeBuffer(length: count * 4, options: .storageModeShared) else {
            throw MetalEngineError.commandBufferFailed
        }
        return buffer
    }

    private typealias Vector = (String, Int) throws -> MTLBuffer

    private func downsample(_ features: [Float], frames: Int, into hidden: MTLBuffer,
                            vector: Vector) throws {
        guard let source = ctx.buffer(features) else { throw MetalEngineError.commandBufferFailed }
        let prefix = LFM3AudioEncoder.downsamplePrefix
        let conv = try ctx.pipeline("audio_stride2", in: "audio_encoder")
        let bias = try ctx.pipeline("audio_mix_bias", in: "audio_encoder")
        // The largest result is the first convolution. Reuse it for the two
        // smaller activations, including the transposed input to lin_out.
        let a = try scratch(64 * ((frames + 1) / 2) * 256)
        let midCount = 32 * ((frames + 3) / 4) * 256
        let b = try scratch(midCount), tmp = try scratch(midCount)
        var height = 128, width = frames
        for (i, stage) in ["in", "mid", "end"].enumerated() {
            let key = prefix + "conv_" + stage
            let positions = (height / 2) * ((width + 1) / 2)
            try ctx.run(conv, buffers: [(i == 0 ? source : a, 0), (try vector(key + ".weight", 256 * 9), 1),
                                        (try vector(key + ".bias", 256), 2), (i == 0 ? a : b, 3)],
                        constants: [(UInt32(height), 4), (UInt32(width), 5), (i == 0 ? 1 : 0, 6)],
                        threads: positions * 256)
            height /= 2
            width = (width + 1) / 2
            if i == 0 { continue }
            let mix = prefix + "lin_" + stage
            try dense(b, tmp, mix, positions: positions, columns: 256, rows: 256)
            try ctx.run(bias, buffers: [(tmp, 0), (try vector(mix + ".bias", 256), 1), (a, 2)],
                        constants: [(UInt32(width), 3), (UInt32(i - 1), 4)], threads: positions * 256)
        }
        try dense(a, b, prefix + "lin_out", positions: width, columns: 4096)
        try ctx.run(bias, buffers: [(b, 0), (try vector(prefix + "lin_out.bias", 768), 1), (hidden, 2)],
                    constants: [(UInt32(width), 3), (2, 4)], threads: width * 768)
    }

    /// Submit the downsampler before encoding the remaining layers on the
    /// same ordered queue. Stateful audio chunks use a separate history path.
    func wholeClip(_ input: [Float], frames: Int, kinds: [String],
                   tensor: (String) throws -> [Float]) throws -> [Float] {
        guard (121...2048).contains(frames), input.count == frames * 128,
              kinds == LFM3AudioEncoder.Config().layerTypes else { throw MetalEngineError.commandBufferFailed }
        let tokens = (frames + 7) / 8
        let rows = (tokens + 31) / 32 * 32
        let h = try scratch(rows * 768), x = try scratch(rows * 768), y = try scratch(rows * 768)
        let z = try scratch(rows * 2304), q = try scratch(rows * 768)
        let k = try scratch(rows * 384), v = try scratch(rows * 384)
        let acts = tokens < 64 ? try scratch(rows * 1792) : nil
        let rms = try ctx.pipeline("rms_norm_rows", in: "lfm3_ops")
        let rope = try ctx.pipeline("rope_heads", in: "lfm3_ops")
        let conv = try ctx.pipeline("conv_gated", in: "lfm3_ops")
        let add = try ctx.pipeline("add_inplace", in: "lfm3_ops")
        let att = try ctx.pipeline("audio_local_attention", in: "audio_encoder")
        let fused = try ctx.pipeline("audio_residual_norm", in: "audio_encoder")
        guard att.threadExecutionWidth == 32, fused.threadExecutionWidth == 32 else {
            throw MetalEngineError.commandBufferFailed
        }
        func vector(_ name: String, _ count: Int) throws -> MTLBuffer {
            if let cached = vectors[name] { return cached }
            let data = try tensor(name)
            guard data.count == count else { throw SafetensorsError.badHeader }
            guard let buffer = ctx.buffer(data) else { throw MetalEngineError.commandBufferFailed }
            vectors[name] = buffer
            return buffer
        }
        func norm(_ input: MTLBuffer, _ name: String, _ output: MTLBuffer, heads: Int = 1) throws {
            let size = heads == 1 ? 768 : 96
            try ctx.runGroups(rms, buffers: [(input, 0), (try vector(name + ".weight", size), 1), (output, 2)],
                              constants: [(UInt32(size), 3), (Float(1e-5).bitPattern, 4)],
                              groups: tokens * heads, threadsPerGroup: 128)
        }

        try ctx.beginBatch()
        defer { ctx.discardBatch() }
        let cold = weights.isEmpty
        try downsample(input, frames: frames, into: h, vector: vector)
        var submitted = [try ctx.submitPrefix()]
        // On errors, drain every submitted batch before reusing its buffers.
        defer { for part in submitted { part.waitUntilCompleted() } }
        try ctx.beginBatch()
        // During the first request, overlap GPU work with mapping the
        // remaining weights. Resident clips keep a single encoder batch.
        for (i, kind) in kinds.enumerated() {
            if cold && (i == 4 || i == 10) {
                submitted.append(try ctx.submitPrefix())
                try ctx.beginBatch()
            }
            let p = LFM3AudioEncoder.encoderPrefix + "layers.\(i)"
            try norm(h, p + ".operator_norm", x)
            if kind == "conv" {
                try dense(x, z, p + ".conv.in_proj", positions: tokens, rows: 2304)
                try ctx.run(conv, buffers: [(z, 0), (try vector(p + ".conv.conv.weight", 2304), 1), (x, 2)],
                            constants: [(UInt32(tokens), 3), (768, 4), (3, 5)], threads: 768)
                try dense(x, y, p + ".conv.out_proj", positions: tokens)
            } else {
                let prefix = p + ".self_attn."
                for (name, dst, heads) in [("q", q, 8), ("k", k, 4)] {
                    try dense(x, z, prefix + name + "_proj", positions: tokens, rows: heads * 96)
                    try norm(z, prefix + name + "_layernorm", y, heads: heads)
                    try ctx.run(rope, buffers: [(y, 0), (dst, 1)],
                                constants: [(UInt32(heads), 2), (96, 3), (Float(1e6).bitPattern, 4), (48, 5)],
                                threads: tokens * heads)
                }
                try dense(x, v, prefix + "v_proj", positions: tokens, rows: 384)
                try ctx.runGroups(att, buffers: [(q, 0), (k, 1), (v, 2), (x, 3)],
                                  groups: tokens * 8, threadsPerGroup: 32)
                try dense(x, y, prefix + "out_proj", positions: tokens)
            }
            let scale = try vector(p + ".ffn_norm.weight", 768)
            try ctx.runGroups(fused, buffers: [(h, 0), (y, 1), (scale, 2), (x, 3)],
                              groups: tokens, threadsPerGroup: 128)
            let f = p + ".feed_forward"
            if let acts {
                try dense(x, acts, f + ".w1", positions: tokens, rows: 1792)
                try dense(x, z, f + ".w3", positions: tokens, rows: 1792)
                try ctx.run(ctx.pipeline("audio_gate", in: "audio_encoder"),
                            buffers: [(acts, 0), (z, 1)], threads: tokens * 1792)
                try dense(acts, y, f + ".w2", positions: tokens, columns: 1792)
            } else {
                try encodeFFN(x, into: y, positions: tokens, hidden: 768, prefix: f)
            }
            try ctx.run(add, buffers: [(h, 0), (y, 1)], threads: tokens * 768)
        }
        try ctx.endBatch()
        while let part = submitted.popLast() {
            part.waitUntilCompleted()
            if let error = part.error { throw error }
        }
        return Array(UnsafeBufferPointer(start: h.contents().assumingMemoryBound(to: Float.self), count: tokens * 768))
    }
}

import Metal

/// M5 feed-forward path. Checkpoint BF16 weights stay file-backed. Only the
/// activations are converted to BF16, and matrix accumulation stays FP32.
final class AudioTensorOps {
    private struct Weight {
        let buffer: MTLBuffer
        let offset: Int
        let rows: Int
    }

    private let store: OllamaModel
    private let ctx: MetalContext
    private let cast: MTLComputePipelineState
    private let swiglu: MTLComputePipelineState
    private let projection: MTLComputePipelineState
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
        cast = try ctx.pipeline("f32_to_bf16", in: "lfm3_ops")
        swiglu = try ctx.pipeline("audio_fused_swiglu", in: "audio_tensorops", metal4: true)
        projection = try ctx.pipeline("audio_projection", in: "audio_tensorops", metal4: true)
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
        guard info.dtype == "BF16", info.shape.count == 2,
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
        let up = try weight(prefix + ".w1.weight", input: hidden)
        let intermediate = up.rows
        let gate = try weight(prefix + ".w3.weight", input: hidden, output: intermediate)
        let down = try weight(prefix + ".w2.weight", input: intermediate, output: hidden)
        let rows = (positions + 31) / 32 * 32
        let source = try reserve(&source, bytes: input.count * 4)
        let packed = try reserve(&packedInput, bytes: rows * hidden * 2)
        let activations = try reserve(&packedIntermediate, bytes: rows * intermediate * 2)
        let output = try reserve(&output, bytes: rows * hidden * 4)
        input.withUnsafeBytes { bytes in
            source.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }

        try ctx.beginBatch()
        defer { ctx.discardBatch() }
        try ctx.run(cast, buffers: [(source, 0), (packed, 1)],
                    constants: [(UInt32(input.count), 2)], threads: rows * hidden)
        let rowTiles = UInt32(rows / 32)
        try ctx.runGroups(swiglu,
                          buffers: [(packed, 0, 0), (up.buffer, up.offset, 1), (gate.buffer, gate.offset, 2),
                                    (activations, 0, 3)],
                          constants: [(UInt32(hidden), 4), (UInt32(intermediate), 5), (rowTiles, 6)],
                          groups: rows / 32 * (intermediate / 32), threadsPerGroup: 32)
        try ctx.runGroups(projection, buffers: [(activations, 0, 0), (down.buffer, down.offset, 1), (output, 0, 2)],
                          constants: [(UInt32(intermediate), 3), (UInt32(hidden), 4), (rowTiles, 5)],
                          groups: rows / 32 * (hidden / 32), threadsPerGroup: 32)
        try ctx.endBatch()
        return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self), count: input.count))
    }
}

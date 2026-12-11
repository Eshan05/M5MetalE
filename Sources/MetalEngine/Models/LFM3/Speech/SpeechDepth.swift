import Metal

/// Optional M5 depth trunk for LFM3 Omni. The first reveal shares the backbone submission.
/// The 12 real rows occupy the front of one 16-row TensorOps tile. Attention
/// only sees real slots. Activations round at matrix inputs, sums stay FP32.
final class SpeechDepth {
    private let ctx: MetalContext
    private let weights: SpeechWeights
    private let root = "model.depth_decoder."
    private var matrices: [String: (MTLBuffer, Int)] = [:]
    private var vectors: [String: MTLBuffer] = [:]
    private let slots, inputs, residual, normed, packed, q, k, v, qr, kr: MTLBuffer
    private let gate, attended, projected, intermediate, logits, head, bias, mask: MTLBuffer
    private let project, fused, cast, norm, add, dot, rope, attention: MTLComputePipelineState

    init(_ weights: SpeechWeights, ctx: MetalContext) throws {
        guard ctx.device.supportsFamily(.apple10), #available(macOS 26, *) else {
            throw MetalEngineError.commandBufferFailed
        }
        self.ctx = ctx
        self.weights = weights
        func allocate(_ n: Int, bytes: Int = 4) throws -> MTLBuffer {
            guard let b = ctx.device.makeBuffer(length: n * bytes, options: .storageModeShared) else {
                throw MetalEngineError.commandBufferFailed
            }
            return b
        }
        slots = try allocate(12*1024)
        inputs = try allocate(12*1024)
        residual = try allocate(12*1024)
        normed = try allocate(12*1024)
        packed = try allocate(16*1024, bytes: 2)
        q = try allocate(16*1024)
        k = try allocate(16*256)
        v = try allocate(16*256)
        qr = try allocate(12*1024)
        kr = try allocate(12*256)
        gate = try allocate(16*32)
        attended = try allocate(12*1024)
        projected = try allocate(16*1024)
        intermediate = try allocate(16*2816, bytes: 2)
        logits = try allocate(4*2017)
        head = try allocate(1024)
        guard let b = try ctx.buffer(weights.load(root+"depth_linear.bias", [12288])),
              let m = try ctx.buffer(weights.load(root+"mask_embedding", [1024])) else {
            throw MetalEngineError.commandBufferFailed
        }
        bias = b
        mask = m
        project = try ctx.pipeline("depth_projection", in: "audio_tensorops", metal4: true)
        fused = try ctx.pipeline("depth_fused_swiglu", in: "audio_tensorops", metal4: true)
        cast = try ctx.pipeline("f32_to_bf16", in: "lfm3_ops")
        norm = try ctx.pipeline("rms_norm_rows", in: "lfm3_ops")
        add = try ctx.pipeline("add_inplace", in: "lfm3_ops")
        dot = try ctx.pipeline("lm_head_bf16_tg_align8", in: "lfm3_ops")
        rope = try ctx.pipeline("norm_rope_heads", in: "lfm3_ops")
        attention = try ctx.pipeline("depth_attention", in: "speech_depth")
    }

    private func matrix(_ key: String, _ rows: Int, _ width: Int) throws -> (MTLBuffer, Int) {
        try mapped(root + key + ".weight", rows, width)
    }

    private func mapped(_ name: String, _ rows: Int, _ width: Int) throws -> (MTLBuffer, Int) {
        if let m = matrices[name] { return m }
        let url = try weights.store.url(name)
        let file = try MappedSafetensors(url: url)
        let info = try file.info(name)
        guard info.dtype == "BF16", info.shape == [rows,width], info.end-info.start == rows*width*2,
              let m = ctx.mappedTensor(url: url, offset: file.fileOffset(info), bytes: info.end-info.start,
                                       alignment: 8) else { throw SpeechError.invalidWeight(name) }
        matrices[name] = m
        return m
    }

    /// Touch just the twelve selected embedding rows. Expanding this whole
    /// BF16 table into a persistent Float array would cost another 198 MB.
    func feedback(_ codes: [Int]) throws -> [Float] {
        let m = try mapped("model.codebook_embedding.weight", 12*2017, 2048)
        let src = m.0.contents().advanced(by: m.1).assumingMemoryBound(to: UInt16.self)
        var x = [Float](repeating: 0, count: 2048)
        for (slot, code) in codes.enumerated() {
            let row = src + (2017*slot + code)*2048
            for j in 0..<2048 { x[j] += Float(bitPattern: UInt32(row[j]) << 16) }
        }
        return x
    }

    private func vector(_ key: String, _ count: Int) throws -> MTLBuffer {
        if let b = vectors[key] { return b }
        guard let b = try ctx.buffer(weights.load(root+key+".weight", [count])) else {
            throw MetalEngineError.commandBufferFailed
        }
        vectors[key] = b
        return b
    }

    private func normalize(_ src: MTLBuffer, _ key: String, _ dst: MTLBuffer, slot: Int? = nil) throws {
        try ctx.runGroups(norm, buffers: [(src, (slot ?? 0)*4096, 0), (vector(key,1024),0,1), (dst,0,2)],
                          constants: [(1024,3), (Float(1e-5).bitPattern,4)],
                          groups: slot == nil ? 12 : 1, threadsPerGroup: 128)
    }

    private func pack(_ src: MTLBuffer) throws {
        try ctx.run(cast, buffers: [(src,0),(packed,1)], constants: [(12288,2)], threads: 16*1024)
    }

    private func linear(_ key: String, _ out: MTLBuffer, rows: Int = 1024, width: Int = 1024) throws {
        let m = try matrix(key,rows,width)
        try ctx.runGroups(project, buffers: [(width == 1024 ? packed : intermediate,0,0),
                                             (m.0,m.1,1),(out,0,2)],
                          constants: [(UInt32(width),3),(UInt32(rows),4),(1,5)],
                          groups: rows/16, threadsPerGroup: 32)
    }

    private func rotate(_ x: MTLBuffer, _ key: String, _ out: MTLBuffer, heads: UInt32) throws {
        try ctx.runGroups(rope, buffers: [(x,0),(vector(key,32),1),(out,2)],
                          constants: [(heads,3),(32,4),(Float(1e-5).bitPattern,5),(Float(1e6).bitPattern,6),
                                      (16,7),(0,8),(heads,9),(0,10),(.max,11)],
                          groups: 12 * Int(heads), threadsPerGroup: 32)
    }

    private func layer(_ index: Int) throws {
        let p = "model.layers.\(index)."
        let a = p+"self_attn."
        try normalize(residual,p+"operator_norm",normed)
        try pack(normed)
        try linear(a+"q_proj",q)
        try linear(a+"k_proj",k,rows:256)
        try linear(a+"v_proj",v,rows:256)
        try linear(a+"gate_proj",gate,rows:32)
        try rotate(q,a+"q_norm",qr,heads:32)
        try rotate(k,a+"k_norm",kr,heads:8)
        try ctx.runGroups(attention, buffers: [(qr,0),(kr,1),(v,2),(gate,3),(attended,4)],
                          groups: 12*32, threadsPerGroup: 32)
        try pack(attended)
        try linear(a+"o_proj",projected)
        try ctx.run(add, buffers: [(residual,0),(projected,1)], threads: 12288)
        try normalize(residual,p+"ffn_norm",normed)
        try pack(normed)
        let up = try matrix(p+"feed_forward.w1",2816,1024)
        let g = try matrix(p+"feed_forward.w3",2816,1024)
        try ctx.runGroups(fused, buffers: [(packed,0,0),(up.0,up.1,1),(g.0,g.1,2),(intermediate,0,3)],
                          constants: [(1024,4),(2816,5),(1,6)], groups: 2816/16, threadsPerGroup: 32)
        try linear(p+"feed_forward.w2",projected,width:2816)
        try ctx.run(add, buffers: [(residual,0),(projected,1)], threads: 12288)
    }

    private(set) var order: [Int] = []

    func plan<R: RandomNumberGenerator>(using rng: inout R) {
        order = (0..<12).shuffled(using: &rng)
    }

    /// No CPU readback of the hidden state between the backbone and the first four heads.
    func prepare(_ hidden: MTLBuffer) throws {
        guard order.count == 12 else { throw SpeechError.invalidInput }
        for slot in 0..<12 {
            inputs.contents().advanced(by: slot * 4096).copyMemory(from: mask.contents(), byteCount: 4096)
        }
        let w = try matrix("depth_linear",12288,2048)
        try ctx.runGroups(dot, buffers: [(w.0,w.1,0),(hidden,0,1),(slots,0,2)],
                          constants: [(2048,3)], groups: 12288, threadsPerGroup: 128)
        try ctx.run(add, buffers: [(slots,0),(bias,1)], threads: 12288)
        try trunk()
        try heads(order.prefix(4))
    }

    private func trunk() throws {
        try ctx.run(ctx.pipeline("copy_rows", in: "lfm3_ops"), buffers: [(inputs,0),(residual,1)],
                    constants: [(0,2),(1024,3),(12,4)], threads: 12288)
        try ctx.run(add, buffers: [(residual,0),(slots,1)], threads: 12288)
        for i in 0..<3 { try layer(i) }
        try normalize(residual,"model.embedding_norm",normed)
    }

    func reveal(codes: [Int], base: Int) throws -> [[Float]] {
        guard codes.count == 12, order.count == 12, base == 0 || base == 4 || base == 8 else {
            throw SpeechError.invalidInput
        }
        if base > 0 {
            try ctx.beginBatch()
            defer { ctx.discardBatch() }
            // Slots remain masked until sampled, and revealed codes are immutable.
            for slot in order[(base - 4)..<base] {
                guard (0..<2017).contains(codes[slot]) else { throw SpeechError.invalidInput }
                let m = try matrix("depth_embeddings.\(slot).embedding",2017,1024)
                let bytes = m.0.contents().advanced(by: m.1+codes[slot]*2048)
                let src = bytes.assumingMemoryBound(to: UInt16.self)
                let values = inputs.contents().assumingMemoryBound(to: Float.self).advanced(by: slot*1024)
                for i in 0..<1024 { values[i] = Float(bitPattern: UInt32(src[i]) << 16) }
            }
            try trunk()
            try heads(order[base..<(base+4)])
            try ctx.endBatch()
        }
        let values = logits.contents().assumingMemoryBound(to: Float.self)
        return (0..<4).map { Array(UnsafeBufferPointer(start: values + $0*2017, count: 2017)) }
    }

    private func heads(_ order: ArraySlice<Int>) throws {
        for (index,slot) in order.enumerated() {
            let key = "depth_embeddings.\(slot)."
            try normalize(normed,key+"embedding_norm",head,slot:slot)
            let w = try matrix(key+"embedding",2017,1024)
            try ctx.runGroups(dot, buffers: [(w.0,w.1,0),(head,0,1),(logits,index*2017*4,2)],
                              constants: [(1024,3)], groups: 2017, threadsPerGroup: 128)
        }
    }
}

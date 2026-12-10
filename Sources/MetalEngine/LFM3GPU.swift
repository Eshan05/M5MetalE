import Foundation
import Metal

/// A quantized linear layer resident on the GPU: weights uploaded once.
final class NVFP4Linear {
    let rows: Int
    let cols: Int
    private let packed: MTLBuffer
    private let scales: MTLBuffer
    private let global: MTLBuffer
    private let pso: MTLComputePipelineState
    private let mtPSO: MTLComputePipelineState

    init(_ ctx: MetalContext, _ matrix: NVFP4Matrix) throws {
        rows = matrix.rows
        cols = matrix.cols
        guard let p = ctx.buffer(matrix.packed),
              let s = ctx.buffer(matrix.scales),
              let g = ctx.buffer([matrix.globalScale]) else {
            throw MetalEngineError.commandBufferFailed
        }
        packed = p
        scales = s
        global = g
        pso = try ctx.pipeline("gemv_nvfp4_mr", in: "nvfp4_gemv")
        mtPSO = try ctx.pipeline("gemv_nvfp4_mt", in: "nvfp4_gemv")
    }

    /// Lean init: uploads straight from a memory-mapped blob, keeping no
    /// host copy of the quantized weights.
    init(_ ctx: MetalContext, _ file: MappedSafetensors, tensor baseName: String) throws {
        let wInfo = try file.info(baseName)
        rows = wInfo.shape[0]
        cols = wInfo.shape[1] * 8
        let packedBuf = try file.withTensor(baseName) { _, raw in
            guard let b = ctx.buffer(bytes: raw) else { throw MetalEngineError.commandBufferFailed }
            return b
        }
        let scalesBuf = try file.withTensor(baseName + ".scale") { _, raw in
            guard let b = ctx.buffer(bytes: raw) else { throw MetalEngineError.commandBufferFailed }
            return b
        }
        let globalBuf = try file.withTensor(baseName + ".global_scale") { _, raw in
            guard let b = ctx.buffer(bytes: raw) else { throw MetalEngineError.commandBufferFailed }
            return b
        }
        packed = packedBuf
        scales = scalesBuf
        global = globalBuf
        pso = try ctx.pipeline("gemv_nvfp4_mr", in: "nvfp4_gemv")
        mtPSO = try ctx.pipeline("gemv_nvfp4_mt", in: "nvfp4_gemv")
    }

    func run(_ ctx: MetalContext, x: MTLBuffer, xOffset: Int = 0, y: MTLBuffer, yOffset: Int = 0) throws {
        try ctx.runGroups(
            pso,
            buffers: [(packed, 0, 0), (scales, 0, 1), (global, 0, 2), (x, xOffset, 3), (y, yOffset, 4)],
            constants: [(UInt32(rows), 5), (UInt32(cols), 6)],
            groups: (rows + 3) / 4,
            threadsPerGroup: 128
        )
    }

    /// Raw weight buffers, for kernels that decode NVFP4 themselves.
    var mppBuffers: (packed: MTLBuffer, scales: MTLBuffer, global: MTLBuffer) {
        (packed, scales, global)
    }

    /// Multi-token: x is [tokens, cols], y is [tokens, rows] at `yOffset`.
    /// Weights are read once per tile of 4 tokens.
    func runTokens(_ ctx: MetalContext, x: MTLBuffer, tokens: Int, y: MTLBuffer, yOffset: Int = 0) throws {
        var start = 0
        while start < tokens {
            let n = min(8, tokens - start)
            try ctx.runGroups(
                mtPSO,
                buffers: [(packed, 0, 0), (scales, 0, 1), (global, 0, 2), (x, 0, 3), (y, yOffset, 4)],
                constants: [
                    (UInt32(rows), 5), (UInt32(cols), 6),
                    (UInt32(start), 7), (UInt32(n), 8),
                ],
                groups: (rows + 3) / 4,
                threadsPerGroup: 128
            )
            start += 8
        }
    }
}

/// Two NVFP4 matrices with the same input width, uploaded as one GPU
/// linear: the packed and scale rows are concatenated and the kernel picks
/// the right global scale per row. Used for w1|w3 (and later q|k|v|gate).
final class NVFP4DualLinear {
    let rowsA: Int
    let rowsB: Int
    let cols: Int
    private let packed: MTLBuffer
    private let scales: MTLBuffer
    private let globals: MTLBuffer
    private let pso: MTLComputePipelineState

    init(_ ctx: MetalContext, _ a: NVFP4Matrix, _ b: NVFP4Matrix) throws {
        precondition(a.cols == b.cols)
        rowsA = a.rows
        rowsB = b.rows
        cols = a.cols
        guard let p = ctx.buffer(a.packed + b.packed),
              let s = ctx.buffer(a.scales + b.scales),
              let g = ctx.buffer([a.globalScale, b.globalScale]) else {
            throw MetalEngineError.commandBufferFailed
        }
        packed = p
        scales = s
        globals = g
        pso = try ctx.pipeline("gemv_nvfp4_dual", in: "nvfp4_gemv")
    }

    func run(_ ctx: MetalContext, x: MTLBuffer, xOffset: Int = 0, y: MTLBuffer, yOffset: Int = 0) throws {
        try ctx.runGroups(
            pso,
            buffers: [(packed, 0, 0), (scales, 0, 1), (globals, 0, 2), (x, xOffset, 3), (y, yOffset, 4)],
            constants: [(UInt32(rowsA), 5), (UInt32(cols), 6)],
            groups: rowsA + rowsB,
            threadsPerGroup: 128
        )
    }
}

struct GPULayer {
    let type: String
    let operatorNorm: MTLBuffer
    let postOperatorNorm: MTLBuffer?
    let ffnNorm: MTLBuffer
    let postFFNNorm: MTLBuffer?
    let w1: NVFP4Linear
    let w2: NVFP4Linear
    let w3: NVFP4Linear
    let inProj: NVFP4Linear?
    let outProj: NVFP4Linear?
    let convKernel: MTLBuffer?
    let qProj: NVFP4Linear?
    let kProj: NVFP4Linear?
    let vProj: NVFP4Linear?
    let oProj: NVFP4Linear?
    let gateProj: NVFP4Linear?
    let qNorm: MTLBuffer?
    let kNorm: MTLBuffer?
}

/// Per-sequence state: KV caches, conv histories, current position.
public final class LFM3Session {
    let engine: LFM3GPUModel
    public let maxContext: Int
    public internal(set) var position = 0
    let kCache: [MTLBuffer?]
    let vCache: [MTLBuffer?]
    let convHistory: [MTLBuffer?]

    public init(engine: LFM3GPUModel, maxContext: Int = 4096) throws {
        self.engine = engine
        self.maxContext = maxContext
        let ctx = engine.ctx
        let cfg = engine.config
        var ks: [MTLBuffer?] = []
        var vs: [MTLBuffer?] = []
        var cs: [MTLBuffer?] = []
        for layer in engine.layers {
            if layer.type == "conv" {
                ks.append(nil)
                vs.append(nil)
                let count = (cfg.convLCache - 1) * cfg.hiddenSize
                guard let b = ctx.device.makeBuffer(
                    length: count * MemoryLayout<Float>.stride,
                    options: .storageModeShared
                ) else { throw MetalEngineError.commandBufferFailed }
                memset(b.contents(), 0, count * MemoryLayout<Float>.stride)
                cs.append(b)
            } else {
                let count = maxContext * cfg.numKVHeads * cfg.headDim
                guard let kb = ctx.device.makeBuffer(
                    length: count * MemoryLayout<Float>.stride,
                    options: .storageModeShared
                ), let vb = ctx.device.makeBuffer(
                    length: count * MemoryLayout<Float>.stride,
                    options: .storageModeShared
                ) else { throw MetalEngineError.commandBufferFailed }
                ks.append(kb)
                vs.append(vb)
                cs.append(nil)
            }
        }
        kCache = ks
        vCache = vs
        convHistory = cs
    }

    /// Context length currently held.
    public var length: Int { position }
}

/// Precomputed media embeddings to splice into the decoder input.
public struct MediaFeatures {
    public let startRow: Int
    public let rows: Int
    public let values: [Float]

    public init(startRow: Int, rows: Int, values: [Float]) {
        precondition(values.count == rows * 2048 || values.count % rows == 0)
        self.startRow = startRow
        self.rows = rows
        self.values = values
    }
}

/// GPU forward for LFM3: Metal kernels for the layer ops, NVFP4 GEMV for
/// linears. The CPU implementation in `LFM3Model` is the oracle.
public final class LFM3GPUModel {
    let ctx: MetalContext
    public let config: LFM3Config
    let layers: [GPULayer]
    let embedding: MTLBuffer
    let embeddingNorm: [Float]
    let embeddingNormBuffer: MTLBuffer
    let fastHead: NVFP4Linear?
    /// Set only when built from a CPU model (oracle/dump workflows).
    let cpuModel: LFM3Model?

    /// Full-precision host model path: keeps the CPU oracle available.
    public init(model: LFM3Model, ctx: MetalContext, quantizedHead: Bool = false) throws {
        self.ctx = ctx
        self.config = model.config
        self.embeddingNorm = model.embeddingNorm
        self.cpuModel = model
        guard let embed = ctx.device.makeBuffer(
            bytes: model.embedBits,
            length: model.embedBits.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared
        ) else {
            throw MetalEngineError.commandBufferFailed
        }
        embedding = embed
        guard let embNorm = ctx.buffer(model.embeddingNorm) else {
            throw MetalEngineError.commandBufferFailed
        }
        embeddingNormBuffer = embNorm
        if quantizedHead {
            let q = NVFP4Matrix.quantize(
                bf16: model.embedBits,
                rows: model.config.vocabSize,
                cols: model.config.hiddenSize
            )
            fastHead = try NVFP4Linear(ctx, q)
        } else {
            fastHead = nil
        }
        layers = try model.layers.map { layer in
            func buf(_ values: [Float]?) throws -> MTLBuffer? {
                guard let values else { return nil }
                guard let b = ctx.buffer(values) else { throw MetalEngineError.commandBufferFailed }
                return b
            }
            return GPULayer(
                type: layer.type,
                operatorNorm: try buf(layer.operatorNorm)!,
                postOperatorNorm: try buf(layer.postOperatorNorm),
                ffnNorm: try buf(layer.ffnNorm)!,
                postFFNNorm: try buf(layer.postFFNNorm),
                w1: try NVFP4Linear(ctx, layer.w1),
                w2: try NVFP4Linear(ctx, layer.w2),
                w3: try NVFP4Linear(ctx, layer.w3),
                inProj: try layer.inProj.map { try NVFP4Linear(ctx, $0) },
                outProj: try layer.outProj.map { try NVFP4Linear(ctx, $0) },
                convKernel: try buf(layer.convKernel),
                qProj: try layer.qProj.map { try NVFP4Linear(ctx, $0) },
                kProj: try layer.kProj.map { try NVFP4Linear(ctx, $0) },
                vProj: try layer.vProj.map { try NVFP4Linear(ctx, $0) },
                oProj: try layer.oProj.map { try NVFP4Linear(ctx, $0) },
                gateProj: try layer.gateProj.map { try NVFP4Linear(ctx, $0) },
                qNorm: try buf(layer.qNorm),
                kNorm: try buf(layer.kNorm)
            )
        }
    }

    /// Lean path: streams the checkpoint's blobs into Metal buffers and keeps
    /// no host copy of any weight. The CPU oracle is unavailable.
    public init(leanFrom store: OllamaModel, ctx: MetalContext, quantizedHead: Bool = false) throws {
        self.ctx = ctx
        let root = try JSONSerialization.jsonObject(with: try store.rawData("config.json")) as? [String: Any] ?? [:]
        let config = try LFM3Config(textConfig: root["text_config"] as? [String: Any] ?? [:])
        self.config = config
        self.cpuModel = nil
        let prefix = "model.language_model"

        // Small vectors come through as float arrays; big matrices stay on GPU.
        func hostVector(_ name: String) throws -> [Float] {
            let file = try MappedSafetensors(url: store.url(name))
            return try file.withTensor(name) { info, raw in
                let count = info.shape.reduce(1, *)
                return (0..<count).map {
                    NVFP4Matrix.bf16ToFloat(raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self))
                }
            }
        }
        func deviceVector(_ name: String) throws -> MTLBuffer? {
            // Kernels read Float32; the checkpoint stores BF16.
            guard let b = ctx.buffer(try hostVector(name)) else {
                throw MetalEngineError.commandBufferFailed
            }
            return b
        }
        func quantized(_ name: String) throws -> NVFP4Linear? {
            guard store.tensorURLs[name] != nil else { return nil }
            let file = try MappedSafetensors(url: store.url(name))
            return try NVFP4Linear(ctx, file, tensor: name)
        }

        let embeddingNorm = try hostVector("\(prefix).embedding_norm.weight")
        self.embeddingNorm = embeddingNorm
        guard let embNormBuf = ctx.buffer(embeddingNorm) else {
            throw MetalEngineError.commandBufferFailed
        }
        embeddingNormBuffer = embNormBuf

        let embedName = "\(prefix).embed_tokens.weight"
        let embedFile = try MappedSafetensors(url: store.url(embedName))
        embedding = try embedFile.withTensor(embedName) { _, raw in
            guard let b = ctx.buffer(bytes: raw) else { throw MetalEngineError.commandBufferFailed }
            return b
        }
        if quantizedHead {
            let q: NVFP4Matrix = try embedFile.withTensor(embedName) { _, raw in
                NVFP4Matrix.quantize(rows: config.vocabSize, cols: config.hiddenSize) { r, out in
                    let base = r * config.hiddenSize
                    for j in 0..<config.hiddenSize {
                        out[j] = NVFP4Matrix.bf16ToFloat(
                            raw.loadUnaligned(fromByteOffset: (base + j) * 2, as: UInt16.self)
                        )
                    }
                }
            }
            fastHead = try NVFP4Linear(ctx, q)
        } else {
            fastHead = nil
        }

        var built: [GPULayer] = []
        for i in 0..<config.numLayers {
            let p = "\(prefix).layers.\(i)"
            let type = config.layerTypes[i]
            if type == "conv" {
                built.append(GPULayer(
                    type: type,
                    operatorNorm: try deviceVector("\(p).operator_norm.weight")!,
                    postOperatorNorm: try deviceVector("\(p).post_operator_norm.weight"),
                    ffnNorm: try deviceVector("\(p).ffn_norm.weight")!,
                    postFFNNorm: try deviceVector("\(p).post_ffn_norm.weight"),
                    w1: try quantized("\(p).feed_forward.w1.weight")!,
                    w2: try quantized("\(p).feed_forward.w2.weight")!,
                    w3: try quantized("\(p).feed_forward.w3.weight")!,
                    inProj: try quantized("\(p).conv.in_proj.weight"),
                    outProj: try quantized("\(p).conv.out_proj.weight"),
                    convKernel: try deviceVector("\(p).conv.conv.weight"),
                    qProj: nil, kProj: nil, vProj: nil, oProj: nil, gateProj: nil,
                    qNorm: nil, kNorm: nil
                ))
            } else {
                built.append(GPULayer(
                    type: type,
                    operatorNorm: try deviceVector("\(p).operator_norm.weight")!,
                    postOperatorNorm: try deviceVector("\(p).post_operator_norm.weight"),
                    ffnNorm: try deviceVector("\(p).ffn_norm.weight")!,
                    postFFNNorm: try deviceVector("\(p).post_ffn_norm.weight"),
                    w1: try quantized("\(p).feed_forward.w1.weight")!,
                    w2: try quantized("\(p).feed_forward.w2.weight")!,
                    w3: try quantized("\(p).feed_forward.w3.weight")!,
                    inProj: nil, outProj: nil, convKernel: nil,
                    qProj: try quantized("\(p).self_attn.q_proj.weight"),
                    kProj: try quantized("\(p).self_attn.k_proj.weight"),
                    vProj: try quantized("\(p).self_attn.v_proj.weight"),
                    oProj: try quantized("\(p).self_attn.o_proj.weight"),
                    gateProj: try quantized("\(p).self_attn.gate_proj.weight"),
                    qNorm: try deviceVector("\(p).self_attn.q_norm.weight"),
                    kNorm: try deviceVector("\(p).self_attn.k_norm.weight")
                ))
            }
        }
        layers = built
    }

    public private(set) var lastGPUSeconds: Double = 0
    public private(set) var perLayerSeconds: [Double] = []
    public private(set) var opLog: [(String, Double)] = []
    private var perOp = false

    private func mark(_ name: String) throws {
        guard perOp else { return }
        let s = try ctx.endBatch()
        opLog.append((name, s))
        try ctx.beginBatch()
    }

    public func forward(
        tokenIDs: [Int],
        dump: ((String, [Float]) -> Void)? = nil,
        session: LFM3Session? = nil,
        argmaxOnly: Bool = false,
        media: MediaFeatures? = nil
    ) throws -> [Float] {
        let h = config.hiddenSize
        precondition(!tokenIDs.isEmpty)
        if let session {
            precondition(session.position + tokenIDs.count <= session.maxContext, "context overflow")
            precondition(session.engine === self)
        }
        poolIndex = 0
        let hidden = try scratch(tokenIDs.count * h)
        guard let idsBuf = ctx.buffer(tokenIDs.map { UInt32($0) }) else {
            throw MetalEngineError.commandBufferFailed
        }
        try run("embed_lookup",
                buffers: [(embedding, 0), (idsBuf, 1), (hidden, 2)],
                constants: [(UInt32(h), 3)],
                threads: tokenIDs.count * h)
        if let media {
            guard let src = ctx.buffer(media.values) else {
                throw MetalEngineError.commandBufferFailed
            }
            try run("copy_rows",
                    buffers: [(src, 0), (hidden, 1)],
                    constants: [(UInt32(media.startRow), 2), (UInt32(h), 3), (UInt32(media.rows), 4)],
                    threads: media.rows * h)
        }
        // One command buffer for the whole forward unless stages are dumped
        // (dumping reads buffers mid-flight and needs each step completed).
        let batched = dump == nil
        let perLayer = batched && ProcessInfo.processInfo.environment["METAL_PER_LAYER"] == "1"
        perOp = batched && ProcessInfo.processInfo.environment["METAL_PER_OP"] == "1"
        opLog = []
        perLayerSeconds = []
        if batched && !perLayer { try ctx.beginBatch() }
        for (i, layer) in layers.enumerated() {
            if perLayer { try ctx.beginBatch() }
            try apply(layer, index: i, hidden: hidden, tokens: tokenIDs.count, dump: dump, session: session)
            if perLayer { perLayerSeconds.append(try ctx.endBatch()) }
        }
        if batched && !perLayer {
            // Final norm + LM head in the same command buffer: no readback.
            let hbuf = try scratch(h)
            let epsBuf = try buffer([config.normEps])
            let normPSO = try ctx.pipeline("rms_norm_rows", in: "lfm3_ops")
            try ctx.runGroups(
                normPSO,
                buffers: [
                    (hidden, (tokenIDs.count - 1) * h * 4, 0),
                    (embeddingNormBuffer, 0, 1), (hbuf, 0, 2), (epsBuf, 0, 4),
                ],
                constants: [(UInt32(h), 3)],
                groups: 1,
                threadsPerGroup: 128
            )
            let outBuf = try scratch(config.vocabSize)
            if let fastHead {
                try fastHead.run(ctx, x: hbuf, y: outBuf)
            } else {
                try run("lm_head_bf16_tg",
                        buffers: [(embedding, 0), (hbuf, 1), (outBuf, 2)],
                        constants: [(UInt32(h), 3)],
                        groups: config.vocabSize, threadsPerGroup: 128)
            }
            if argmaxOnly {
                // Argmax inside the same command buffer: only 2 floats come back.
                let amPso = try ctx.pipeline("argmax_f32", in: "lfm3_ops")
                let amOut = try scratch(2)
                try ctx.runGroups(amPso, buffers: [(outBuf, 0, 0), (amOut, 0, 1)],
                                  constants: [(UInt32(config.vocabSize), 2)],
                                  groups: 1, threadsPerGroup: 1024)
                lastGPUSeconds = try ctx.endBatch()
                if let session { session.position += tokenIDs.count }
                let r = read(amOut, count: 2)
                return [r[1]]
            }
            lastGPUSeconds = try ctx.endBatch()
            if let session { session.position += tokenIDs.count }
            return read(outBuf, count: config.vocabSize)
        }
        if batched && !perLayer { lastGPUSeconds = try ctx.endBatch() }
        if let session { session.position += tokenIDs.count }
        let out = read(hidden, count: tokenIDs.count * h)
        var last = Array(out[(tokenIDs.count - 1) * h ..< tokenIDs.count * h])
        last = rmsNorm(last, embeddingNorm, eps: config.normEps)
        return try logitsGPU(last)
    }

    /// Tied LM head on the GPU: BF16 embedding rows dotted with `h`.
    private func logitsGPU(_ h: [Float]) throws -> [Float] {
        let hidden = config.hiddenSize
        let vocab = config.vocabSize
        let hb = try buffer(h)
        let out = try scratch(vocab)
        if let fastHead {
            try fastHead.run(ctx, x: hb, y: out)
        } else {
            try run("lm_head_bf16_tg",
                    buffers: [(embedding, 0), (hb, 1), (out, 2)],
                    constants: [(UInt32(hidden), 3)],
                    groups: vocab, threadsPerGroup: 128)
        }
        return read(out, count: vocab)
    }

    // MARK: - Layer

    private func apply(
        _ layer: GPULayer, index: Int, hidden: MTLBuffer, tokens: Int,
        dump: ((String, [Float]) -> Void)?, session: LFM3Session? = nil
    ) throws {
        let h = config.hiddenSize
        let startPos = session?.position ?? 0
        let normed = try scratch(tokens * h)
        try rmsRows(x: hidden, w: layer.operatorNorm, out: normed, rows: tokens, n: h)
        dump?("\(index).normed", read(normed, count: tokens * h))

        var op: MTLBuffer
        if layer.type == "conv" {
            if let session {
                op = try convCached(layer, normed, tokens, history: session.convHistory[index]!)
            } else {
                op = try conv(layer, normed, tokens, dump: dump)
            }
        } else {
            if let session {
                op = try attentionCached(layer, normed, tokens, startPos: startPos,
                                         k: session.kCache[index]!, v: session.vCache[index]!)
            } else {
                op = try attention(layer, normed, tokens)
            }
        }
        dump?("\(index).op", read(op, count: tokens * h))

        if dump != nil {
            if let post = layer.postOperatorNorm {
                let tmp = try scratch(tokens * h)
                try rmsRows(x: op, w: post, out: tmp, rows: tokens, n: h)
                op = tmp
            }
            dump?("\(index).op_post", read(op, count: tokens * h))
            try addInPlace(hidden, op, count: tokens * h)
            dump?("\(index).h1", read(hidden, count: tokens * h))
        } else if let post = layer.postOperatorNorm {
            // Fused: hidden += rmsnorm(op) in one pass.
            try rmsRowsAdd(x: op, w: post, into: hidden, rows: tokens, n: h)
        } else {
            try addInPlace(hidden, op, count: tokens * h)
        }

        let ffnIn = try scratch(tokens * h)
        try rmsRows(x: hidden, w: layer.ffnNorm, out: ffnIn, rows: tokens, n: h)
        dump?("\(index).ffn_in", read(ffnIn, count: tokens * h))
        try mark("\(index).ffn_norm")

        let f = config.intermediateSize
        let a: MTLBuffer
        let b: MTLBuffer
        if tokens > 1 {
            a = try projectMPP(layer.w1, x: ffnIn, tokens: tokens)
            b = try projectMPP(layer.w3, x: ffnIn, tokens: tokens)
        } else {
            a = try scratch(f)
            b = try scratch(f)
            try layer.w1.run(ctx, x: ffnIn, y: a)
            try layer.w3.run(ctx, x: ffnIn, y: b)
        }
        try mark("\(index).w1w3")
        let act = try scratch(tokens * f)
        try elementwise("swiglu", a, b, act, count: tokens * f)
        let ffn: MTLBuffer
        if tokens > 1 {
            ffn = try projectMPP(layer.w2, x: act, tokens: tokens)
        } else {
            ffn = try scratch(h)
            try layer.w2.run(ctx, x: act, y: ffn)
        }
        try mark("\(index).w2")
        dump?("\(index).ffn", read(ffn, count: tokens * h))

        if dump != nil {
            var ffnFinal = ffn
            if let post = layer.postFFNNorm {
                let tmp = try scratch(tokens * h)
                try rmsRows(x: ffn, w: post, out: tmp, rows: tokens, n: h)
                ffnFinal = tmp
            }
            dump?("\(index).ffn_post", read(ffnFinal, count: tokens * h))
            try addInPlace(hidden, ffnFinal, count: tokens * h)
            dump?("\(index).h2", read(hidden, count: tokens * h))
        } else if let post = layer.postFFNNorm {
            try rmsRowsAdd(x: ffn, w: post, into: hidden, rows: tokens, n: h)
        } else {
            try addInPlace(hidden, ffn, count: tokens * h)
        }
    }

    private func conv(_ layer: GPULayer, _ x: MTLBuffer, _ tokens: Int, dump: ((String, [Float]) -> Void)?) throws -> MTLBuffer {
        let h = config.hiddenSize
        guard let inProj = layer.inProj, let outProj = layer.outProj, let kernel = layer.convKernel else {
            throw MetalEngineError.commandBufferFailed
        }
        let proj = try scratch(tokens * 3 * h)
        for t in 0..<tokens {
            try inProj.run(ctx, x: x, xOffset: t * h * 4, y: proj, yOffset: t * 3 * h * 4)
        }
        let out = try scratch(tokens * h)
        if dump == nil && ProcessInfo.processInfo.environment["NO_CONV_FUSE"] == nil {
            let gated = try scratch(tokens * h)
            try run("conv_gated",
                    buffers: [(proj, 0), (kernel, 1), (gated, 2)],
                    constants: [(UInt32(tokens), 3), (UInt32(h), 4), (UInt32(config.convLCache), 5)],
                    threads: h)
            for t in 0..<tokens {
                try outProj.run(ctx, x: gated, xOffset: t * h * 4, y: out, yOffset: t * h * 4)
            }
            return out
        }
        let convIn = try scratch(tokens * h)
        let gate = try scratch(tokens * h)
        try run("split_conv_input",
                buffers: [(proj, 0), (convIn, 1), (gate, 2)],
                constants: [(UInt32(h), 3)],
                threads: tokens * h)
        let raw = try scratch(tokens * h)
        try run("conv_causal",
                buffers: [(convIn, 0), (kernel, 1), (raw, 2)],
                constants: [(UInt32(tokens), 3), (UInt32(h), 4), (UInt32(config.convLCache), 5)],
                threads: h)
        let gated = try scratch(tokens * h)
        try elementwise("mul", gate, raw, gated, count: tokens * h)
        for t in 0..<tokens {
            try outProj.run(ctx, x: gated, xOffset: t * h * 4, y: out, yOffset: t * h * 4)
        }
        return out
    }

    private func attention(_ layer: GPULayer, _ x: MTLBuffer, _ tokens: Int) throws -> MTLBuffer {
        let cfg = config
        let h = cfg.hiddenSize
        let heads = cfg.numHeads, kvHeads = cfg.numKVHeads, d = cfg.headDim
        guard let qP = layer.qProj, let kP = layer.kProj, let vP = layer.vProj,
              let oP = layer.oProj, let gP = layer.gateProj,
              let qN = layer.qNorm, let kN = layer.kNorm else {
            throw MetalEngineError.commandBufferFailed
        }
        let q = try scratch(tokens * heads * d)
        let k = try scratch(tokens * kvHeads * d)
        let v = try scratch(tokens * kvHeads * d)
        let gate = try scratch(tokens * heads)
        for t in 0..<tokens {
            try qP.run(ctx, x: x, xOffset: t * h * 4, y: q, yOffset: t * heads * d * 4)
            try kP.run(ctx, x: x, xOffset: t * h * 4, y: k, yOffset: t * kvHeads * d * 4)
            try vP.run(ctx, x: x, xOffset: t * h * 4, y: v, yOffset: t * kvHeads * d * 4)
            try gP.run(ctx, x: x, xOffset: t * h * 4, y: gate, yOffset: t * heads * 4)
        }
        try run("sigmoid_inplace", buffers: [(gate, 0)], threads: tokens * heads)

        let qn = try scratch(tokens * heads * d)
        let kn = try scratch(tokens * kvHeads * d)
        try rmsHeads(x: q, w: qN, out: qn, rows: tokens, heads: heads, d: d)
        try rmsHeads(x: k, w: kN, out: kn, rows: tokens, heads: kvHeads, d: d)

        let sliding = layer.type == "sliding_attention"
        let theta = sliding ? cfg.slidingRopeTheta : cfg.fullRopeTheta
        let rotated = sliding ? d / 2 : Int(Float(d) * cfg.fullPartialRotary) / 2
        let qr = try scratch(tokens * heads * d)
        let kr = try scratch(tokens * kvHeads * d)
        for (src, dst, count) in [(qn, qr, heads), (kn, kr, kvHeads)] {
            try run("rope_heads",
                    buffers: [(src, 0), (dst, 1)],
                    constants: [(UInt32(count), 2), (UInt32(d), 3), (UInt32(rotated), 5)],
                    floats: [(theta, 4)],
                    threads: tokens * count)
        }

        let attn = try scratch(tokens * heads * d)
        try run("attention_gated",
                buffers: [(qr, 0), (kr, 1), (v, 2), (gate, 3), (attn, 4)],
                constants: [
                    (UInt32(tokens), 5), (UInt32(heads), 6), (UInt32(kvHeads), 7),
                    (UInt32(d), 8), (UInt32(sliding ? 1 : 0), 10), (UInt32(cfg.slidingWindow), 11),
                ],
                floats: [(1 / sqrtf(Float(d)), 9)],
                threads: tokens * heads)
        let out = try scratch(tokens * h)
        for t in 0..<tokens {
            try oP.run(ctx, x: attn, xOffset: t * heads * d * 4, y: out, yOffset: t * h * 4)
        }
        return out
    }

    /// Conv path with rolling history, shared by prefill and decode.
    private func convCached(_ layer: GPULayer, _ x: MTLBuffer, _ tokens: Int, history: MTLBuffer) throws -> MTLBuffer {
        let h = config.hiddenSize
        guard let inProj = layer.inProj, let outProj = layer.outProj, let kernel = layer.convKernel else {
            throw MetalEngineError.commandBufferFailed
        }
        let proj = try scratch(tokens * 3 * h)
        if tokens > 1 {
            try inProj.runTokens(ctx, x: x, tokens: tokens, y: proj)
        } else {
            try inProj.run(ctx, x: x, y: proj)
        }
        let gated = try scratch(tokens * h)
        try run("conv_chunk",
                buffers: [(proj, 0), (history, 1), (kernel, 2), (gated, 3)],
                constants: [(UInt32(tokens), 4), (UInt32(h), 5), (UInt32(config.convLCache), 6)],
                threads: h)
        let out = try scratch(tokens * h)
        if tokens > 1 {
            try outProj.runTokens(ctx, x: gated, tokens: tokens, y: out)
        } else {
            try outProj.run(ctx, x: gated, y: out)
        }
        return out
    }

    /// Attention path reading/writing the KV cache, shared by prefill and decode.
    private func attentionCached(
        _ layer: GPULayer, _ x: MTLBuffer, _ tokens: Int, startPos: Int,
        k kCache: MTLBuffer, v vCache: MTLBuffer
    ) throws -> MTLBuffer {
        let cfg = config
        let h = cfg.hiddenSize
        let heads = cfg.numHeads, kvHeads = cfg.numKVHeads, d = cfg.headDim
        guard let qP = layer.qProj, let kP = layer.kProj, let vP = layer.vProj,
              let oP = layer.oProj, let gP = layer.gateProj,
              let qN = layer.qNorm, let kN = layer.kNorm else {
            throw MetalEngineError.commandBufferFailed
        }
        let q = try scratch(tokens * heads * d)
        let k = try scratch(tokens * kvHeads * d)
        let gate = try scratch(tokens * heads)
        try mark("attn_in")
        if tokens > 1 {
            try qP.runTokens(ctx, x: x, tokens: tokens, y: q)
            try kP.runTokens(ctx, x: x, tokens: tokens, y: k)
            try vP.runTokens(ctx, x: x, tokens: tokens, y: vCache, yOffset: startPos * kvHeads * d * 4)
            try gP.runTokens(ctx, x: x, tokens: tokens, y: gate)
        } else {
            try qP.run(ctx, x: x, y: q)
            try kP.run(ctx, x: x, y: k)
            try vP.run(ctx, x: x, y: vCache, yOffset: startPos * kvHeads * d * 4)
            try gP.run(ctx, x: x, y: gate)
        }
        // attention_cache applies the sigmoid to the gate itself.

        let sliding = layer.type == "sliding_attention"
        let theta = sliding ? cfg.slidingRopeTheta : cfg.fullRopeTheta
        let rotated = sliding ? d / 2 : Int(Float(d) * cfg.fullPartialRotary) / 2
        let qr = try scratch(tokens * heads * d)
        try run("norm_rope_heads",
                buffers: [(q, 0), (qN, 1), (qr, 2)],
                constants: [
                    (UInt32(heads), 3), (UInt32(d), 4), (UInt32(rotated), 7),
                    (UInt32(startPos), 8), (UInt32(heads), 9), (UInt32(0), 10),
                ],
                floats: [(cfg.normEps, 5), (theta, 6)],
                groups: tokens * heads, threadsPerGroup: 128)
        try run("norm_rope_heads",
                buffers: [(k, 0), (kN, 1), (kCache, 2)],
                constants: [
                    (UInt32(kvHeads), 3), (UInt32(d), 4), (UInt32(rotated), 7),
                    (UInt32(startPos), 8), (UInt32(kvHeads), 9), (UInt32(startPos), 10),
                ],
                floats: [(cfg.normEps, 5), (theta, 6)],
                groups: tokens * kvHeads, threadsPerGroup: 128)
        try mark("qk norm+rope")

        let attn = try scratch(tokens * heads * d)
        try run("attention_cache",
                buffers: [(qr, 0), (kCache, 1), (vCache, 2), (gate, 3), (attn, 4)],
                constants: [
                    (UInt32(tokens), 5), (UInt32(startPos), 6), (UInt32(heads), 7),
                    (UInt32(kvHeads), 8), (UInt32(d), 9), (UInt32(sliding ? 1 : 0), 11),
                    (UInt32(cfg.slidingWindow), 12),
                ],
                floats: [(1 / sqrtf(Float(d)), 10)],
                groups: tokens * heads, threadsPerGroup: 128)
        try mark("attention")
        let out = try scratch(tokens * h)
        if tokens > 1 {
            try oP.runTokens(ctx, x: attn, tokens: tokens, y: out)
        } else {
            try oP.run(ctx, x: attn, y: out)
        }
        try mark("o_proj")
        return out
    }

    // MARK: - Ops

    private var mppPipeline: MTLComputePipelineState?

    /// Fused NVFP4 projection with cooperative FP32 accumulation (BK=64).
    private static let mppPrefillSource = """
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;
    constant float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    inline float e4m3_to_float(uchar b) {
        uint bits = uint(b);
        float sign = ((bits >> 7) & 1u) == 1u ? -1.0f : 1.0f;
        uint exp = (bits >> 3) & 0xFu;
        float man = float(bits & 0x7u) / 8.0f;
        if (exp == 0u) { return sign * man * exp2(-6.0f); }
        return sign * (1.0f + man) * exp2(float(exp) - 7.0f);
    }
    kernel void proj_nvfp4(device const uint *w [[buffer(0)]],
                           device const uchar *scales [[buffer(1)]],
                           device const float *gscale [[buffer(2)]],
                           device bfloat *A [[buffer(3)]],
                           device float *C [[buffer(4)]],
                           constant uint &Kc [[buffer(5)]],
                           constant uint &Nc [[buffer(6)]],
                           constant uint &tilesM [[buffer(7)]],
                           constant uint &yOffset [[buffer(8)]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgsize [[threads_per_threadgroup]]) {
        constexpr int s = 32;
        constexpr int bk = 64;
        const int K = int(Kc), N = int(Nc);
        const uint tm = tgid % tilesM, tn = tgid / tilesM;
        threadgroup bfloat wTile[s][bk];
        auto a0 = tensor(A + tm * s * K, dextents<int, 2>{bk, s}, array<int, 2>{1, K});
        auto b = tensor(&wTile[0][0], dextents<int, 2>{bk, s}, array<int, 2>{1, bk});
        auto c = tensor(C + yOffset + tm * s * N + tn * s, dextents<int, 2>{s, s}, array<int, 2>{1, N});
        constexpr auto desc = matmul2d_descriptor(s, s, bk, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
        for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        const float g = gscale[0];
        for (int k0 = 0; k0 < K; k0 += bk) {
            constexpr uint blocksPerRow = bk / 16;
            for (uint block = tid; block < s * blocksPerRow; block += tgsize) {
                uint r = block / blocksPerRow;
                uint offset = (block % blocksPerRow) * 16;
                uint row = tn * s + r;
                uint kk = uint(k0) + offset;
                float sc = e4m3_to_float(scales[row * (K / 16) + kk / 16]) * g;
                uint first = w[row * (K / 8) + kk / 8];
                uint second = w[row * (K / 8) + kk / 8 + 1];
                for (uint j = 0; j < 8; ++j) {
                    wTile[r][offset + j] = bfloat(kE2M1[(first >> (4 * j)) & 0xFu] * sc);
                    wTile[r][offset + 8 + j] = bfloat(kE2M1[(second >> (4 * j)) & 0xFu] * sc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto a = tensor(A + tm * s * K + k0, dextents<int, 2>{bk, s}, array<int, 2>{1, K});
            op.run(a, b, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc.store(c);
    }
    """

    private func mppPrefillPSO() throws -> MTLComputePipelineState {
        if let existing = mppPipeline { return existing }
        let options = MTLCompileOptions()
        if #available(macOS 26.0, *) {
            options.languageVersion = .version4_0
        } else {
            throw MetalEngineError.commandBufferFailed
        }
        let library = try ctx.device.makeLibrary(source: Self.mppPrefillSource, options: options)
        guard let fn = library.makeFunction(name: "proj_nvfp4") else {
            throw MetalEngineError.functionNotFound("proj_nvfp4")
        }
        let pso = try ctx.device.makeComputePipelineState(function: fn)
        mppPipeline = pso
        return pso
    }

    /// TensorOps NVFP4 projection over `tokens` rows. Returns a buffer of
    /// ceil(tokens/32)*32 rows; the first `tokens` rows are valid.
    private func projectMPP(
        _ linear: NVFP4Linear, x: MTLBuffer, tokens: Int, yOffset: Int = 0, into: MTLBuffer? = nil
    ) throws -> MTLBuffer {
        precondition(linear.rows % 32 == 0)
        let mp = (tokens + 31) / 32 * 32
        let pso = try mppPrefillPSO()
        let w = linear.mppBuffers
        let packed = try scratch(mp * linear.cols / 2)   // bytes = mp*cols*2
        memset(packed.contents(), 0, mp * linear.cols * 2)
        try run("f32_to_bf16", buffers: [(x, 0), (packed, 1)], threads: tokens * linear.cols)
        let y = try into ?? scratch(mp * linear.rows)
        try ctx.runGroups(
            pso,
            buffers: [(w.packed, 0, 0), (w.scales, 0, 1), (w.global, 0, 2), (packed, 0, 3), (y, 0, 4)],
            constants: [
                (UInt32(linear.cols), 5), (UInt32(linear.rows), 6),
                (UInt32(mp / 32), 7), (UInt32(yOffset), 8),
            ],
            groups: (mp / 32) * (linear.rows / 32),
            threadsPerGroup: 32
        )
        return y
    }

    private func rmsRows(x: MTLBuffer, w: MTLBuffer, out: MTLBuffer, rows: Int, n: Int) throws {
        try run("rms_norm_rows", buffers: [(x, 0), (w, 1), (out, 2)],
                constants: [(UInt32(n), 3)], floats: [(config.normEps, 4)],
                groups: rows, threadsPerGroup: 128)
    }

    private func rmsRowsAdd(x: MTLBuffer, w: MTLBuffer, into out: MTLBuffer, rows: Int, n: Int) throws {
        try run("rms_norm_rows_add", buffers: [(x, 0), (w, 1), (out, 2)],
                constants: [(UInt32(n), 3)], floats: [(config.normEps, 4)],
                groups: rows, threadsPerGroup: 128)
    }

    private func rmsHeads(x: MTLBuffer, w: MTLBuffer, out: MTLBuffer, rows: Int, heads: Int, d: Int) throws {
        try run("rms_norm_heads", buffers: [(x, 0), (w, 1), (out, 2)],
                constants: [(UInt32(heads), 3), (UInt32(d), 4)],
                floats: [(config.normEps, 5)],
                groups: rows * heads, threadsPerGroup: 128)
    }

    private func elementwise(_ fn: String, _ a: MTLBuffer, _ b: MTLBuffer, _ out: MTLBuffer, count: Int) throws {
        try run(fn, buffers: [(a, 0), (b, 1), (out, 2)], threads: count)
    }

    private func addInPlace(_ a: MTLBuffer, _ b: MTLBuffer, count: Int) throws {
        try run("add_inplace", buffers: [(a, 0), (b, 1)], threads: count)
    }

    private var scalarCache: [UInt32: MTLBuffer] = [:]

    /// One buffer per distinct scalar value, reused across dispatches.
    private func scalarBuffer(_ value: Float) throws -> MTLBuffer {
        let key = value.bitPattern
        if let cached = scalarCache[key] { return cached }
        guard let b = ctx.buffer([value]) else { throw MetalEngineError.commandBufferFailed }
        scalarCache[key] = b
        return b
    }

    private func run(
        _ function: String,
        buffers: [(MTLBuffer, Int)],
        constants: [(UInt32, Int)] = [],
        floats: [(Float, Int)] = [],
        threads: Int? = nil,
        groups: Int? = nil,
        threadsPerGroup: Int = 128
    ) throws {
        let pso = try ctx.pipeline(function, in: "lfm3_ops")
        var all = buffers.map { (buffer: $0.0, offset: 0, index: $0.1) }
        for (value, index) in floats {
            all.append((buffer: try scalarBuffer(value), offset: 0, index: index))
        }
        if let groups {
            try ctx.runGroups(pso, buffers: all, constants: constants,
                              groups: groups, threadsPerGroup: threadsPerGroup)
        } else {
            try ctx.run(pso, buffers: all, constants: constants, threads: threads ?? 1)
        }
    }

    // MARK: - Buffers

    private func buffer(_ values: [Float]) throws -> MTLBuffer {
        guard let b = ctx.buffer(values) else { throw MetalEngineError.commandBufferFailed }
        return b
    }

    private var pool: [MTLBuffer] = []
    private var poolIndex = 0

    /// Reusable scratch: buffers are recycled across forwards (the pool is
    /// reset at the start of each forward, after the previous one completed).
    private func scratch(_ floats: Int) throws -> MTLBuffer {
        let bytes = floats * MemoryLayout<Float>.stride
        if poolIndex < pool.count {
            let existing = pool[poolIndex]
            poolIndex += 1
            if existing.length >= bytes { return existing }
            guard let bigger = ctx.device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw MetalEngineError.commandBufferFailed
            }
            pool[poolIndex - 1] = bigger
            return bigger
        }
        guard let b = ctx.device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw MetalEngineError.commandBufferFailed
        }
        pool.append(b)
        poolIndex += 1
        return b
    }

    private func read(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: p, count: count))
    }
}

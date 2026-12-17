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
    private let rowsPerGroup: Int
    private let threadsPerGroup: Int

    private static func launch(for ctx: MetalContext, rows: Int, cols: Int) -> (
        kernel: String, rows: Int, threads: Int
    ) {
        guard ctx.device.supportsFamily(.apple10), cols.isMultiple(of: 16) else {
            return ("gemv_nvfp4_mr", 4, 128)
        }
        if ctx.projectionLayout == .fourRows {
            // Share each input block across four output rows. Keep 256
            // groups for the down projection by using two SIMDs per group.
            if rows == 128_000 && cols == 2048 { return ("gemv_nvfp4_s4", 4, 32) }
            if rows == 2048 && cols == 7680 { return ("gemv_nvfp4_s4", 8, 64) }
            if rows == 2048 && cols == 2048 { return ("gemv_nvfp4_s2", 8, 128) }
        } else if ctx.projectionLayout == .paired {
            if rows == 128_000 && cols == 2048 { return ("gemv_nvfp4_s2", 2, 32) }
            if rows == 2048 && cols == 7680 { return ("gemv_nvfp4_s2", 16, 256) }
        }
        if rows == 128_000 && cols == 2048 { return ("gemv_nvfp4_s1", 1, 32) }
        if rows == 2048 && cols == 7680 { return ("gemv_nvfp4_s1", 8, 256) }
        if cols == 2048 && (rows == 6144 || rows == 7680) { return ("gemv_nvfp4_s2", 8, 128) }
        return ("gemv_nvfp4_s1", 4, 128)
    }

    convenience init(_ ctx: MetalContext, _ matrix: NVFP4Matrix) throws {
        guard let p = ctx.buffer(matrix.packed), let s = ctx.buffer(matrix.scales),
              let g = ctx.buffer([matrix.globalScale]) else { throw MetalEngineError.commandBufferFailed }
        try self.init(ctx, rows: matrix.rows, cols: matrix.cols, buffers: (p, s, g))
    }

    init(_ ctx: MetalContext, rows: Int, cols: Int, buffers: (MTLBuffer, MTLBuffer, MTLBuffer)) throws {
        self.rows = rows
        self.cols = cols
        (packed, scales, global) = buffers
        let launch = Self.launch(for: ctx, rows: rows, cols: cols)
        rowsPerGroup = launch.rows
        threadsPerGroup = launch.threads
        pso = try ctx.pipeline(launch.kernel, in: "nvfp4_gemv")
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
        let launch = Self.launch(for: ctx, rows: rows, cols: cols)
        rowsPerGroup = launch.rows
        threadsPerGroup = launch.threads
        pso = try ctx.pipeline(launch.kernel, in: "nvfp4_gemv")
        mtPSO = try ctx.pipeline("gemv_nvfp4_mt", in: "nvfp4_gemv")
    }

    func run(_ ctx: MetalContext, x: MTLBuffer, xOffset: Int = 0, y: MTLBuffer, yOffset: Int = 0) throws {
        try ctx.runGroups(
            pso,
            buffers: [(packed, 0, 0), (scales, 0, 1), (global, 0, 2), (x, xOffset, 3), (y, yOffset, 4)],
            constants: [(UInt32(rows), 5), (UInt32(cols), 6)],
            groups: (rows + rowsPerGroup - 1) / rowsPerGroup,
            threadsPerGroup: threadsPerGroup
        )
    }

    /// Raw weight buffers, for kernels that decode NVFP4 themselves.
    var mppBuffers: (packed: MTLBuffer, scales: MTLBuffer, global: MTLBuffer) {
        (packed, scales, global)
    }

    /// Multi-token: x is [tokens, cols], y is [tokens, rows] at `yOffset`.
    /// Each group shares weights across up to eight input rows.
    func runTokens(_ ctx: MetalContext, x: MTLBuffer, tokens: Int, y: MTLBuffer, yOffset: Int = 0) throws {
        try ctx.runGroups(
            mtPSO,
            buffers: [(packed, 0, 0), (scales, 0, 1), (global, 0, 2), (x, 0, 3), (y, yOffset, 4)],
            constants: [(UInt32(rows), 5), (UInt32(cols), 6), (UInt32(tokens), 7)],
            groups: ((rows + 3) / 4) * ((tokens + 7) / 8),
            threadsPerGroup: 128
        )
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

enum Int8KV {
    // Each page stores 16 contiguous 128-byte vectors followed by their
    // four half scales per vector. Keep in sync with lfm3_gqa.metal.
    static func byteCount(heads: Int) -> Int {
        let pages = (heads + 15) / 16
        return pages * 16 * (128 + 4 * MemoryLayout<Float16>.stride)
    }
}

/// Per-sequence state: KV caches, conv histories, current position.
public final class LFM3Session {
    public static let supportedContext = 32_768
    package static let prefillBatchSize = 512
    let engine: LFM3GPUModel
    /// Storage precision for full-attention K/V. Sliding attention uses FP32.
    public enum FullAttentionCache {
        case float32
        case float16
        /// Signed 8-bit blocks of 32 elements with a half-precision scale.
        case int8
    }

    public let maxContext: Int
    public let fullAttentionCache: FullAttentionCache
    public internal(set) var position = 0
    let slidingCacheMask: UInt32
    let kCache: [MTLBuffer?]
    let vCache: [MTLBuffer?]
    let convHistory: [MTLBuffer?]

    public init(
        engine: LFM3GPUModel, maxContext: Int = 4096, fullAttentionCache: FullAttentionCache = .float32
    ) throws {
        guard (1...Self.supportedContext).contains(maxContext) else {
            throw MetalEngineError.contextLimitExceeded(Self.supportedContext)
        }
        self.engine = engine
        self.maxContext = maxContext
        self.fullAttentionCache = fullAttentionCache
        if fullAttentionCache != .float32, engine.config.headDim != 128 {
            throw MetalEngineError.unsupportedLongContext
        }
        let ctx = engine.ctx
        let cfg = engine.config
        // Include enough room for every new row plus all rows visible to the
        // first query of a batched append. Absolute RoPE positions stay intact.
        let ringRows = 2 * Self.prefillBatchSize
        let slidingRows = maxContext > ringRows && cfg.slidingWindow <= Self.prefillBatchSize
            && engine.layers.contains { $0.type == "sliding_attention" }
            ? ringRows : 0
        slidingCacheMask = slidingRows > 0 ? UInt32(slidingRows - 1) : UInt32.max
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
                let precision: FullAttentionCache = layer.type == "full_attention"
                    ? fullAttentionCache : .float32
                let rows = if slidingRows > 0 && layer.type == "sliding_attention" {
                    slidingRows
                } else {
                    precision == .float16 ? (maxContext + 63) / 64 * 64 : maxContext
                }
                let vectors = rows * cfg.numKVHeads
                let bytes = switch precision {
                case .float32: vectors * cfg.headDim * MemoryLayout<Float>.stride
                case .float16: vectors * cfg.headDim * MemoryLayout<Float16>.stride
                case .int8: Int8KV.byteCount(heads: vectors)
                }
                guard let kb = ctx.device.makeBuffer(
                    length: bytes,
                    options: .storageModeShared
                ), let vb = ctx.device.makeBuffer(
                    length: bytes,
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
public struct MediaFeatures: Sendable {
    public struct Span: Sendable {
        public let startRow: Int
        public let rows: Int
        public let values: [Float]
        public init(startRow: Int, rows: Int, values: [Float]) {
            precondition(rows > 0 && values.count.isMultiple(of: rows))
            self.startRow = startRow
            self.rows = rows
            self.values = values
        }
    }

    public let spans: [Span]

    public init(spans: [Span]) {
        self.spans = spans
    }

    public init(startRow: Int, rows: Int, values: [Float]) {
        spans = [Span(startRow: startRow, rows: rows, values: values)]
    }

    package func slice(_ rows: Range<Int>, width: Int) -> MediaFeatures? {
        let selected: [Span] = spans.compactMap { span in
            let first = max(rows.lowerBound, span.startRow)
            let last = min(rows.upperBound, span.startRow + span.rows)
            guard first < last else { return nil }
            let values = span.values[((first - span.startRow) * width)..<((last - span.startRow) * width)]
            return Span(startRow: first - rows.lowerBound, rows: last - first, values: Array(values))
        }
        return selected.isEmpty ? nil : MediaFeatures(spans: selected)
    }
}

/// GPU forward for LFM3: Metal kernels for the layer ops, NVFP4 GEMV for
/// linears. The CPU implementation in `LFM3Model` is the oracle.
public final class LFM3GPUModel {
    let ctx: MetalContext
    public let config: LFM3Config
    let layers: [GPULayer]
    let embedding: MTLBuffer
    let embeddingOffset: Int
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
        embeddingOffset = 0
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
        let embeddingURL = try store.url(embedName)
        let embedFile = try MappedSafetensors(url: embeddingURL)
        let info = try embedFile.info(embedName)
        if let (shared, offset) = ctx.mappedTensor(url: embeddingURL, offset: embedFile.fileOffset(info),
                                                   bytes: info.end - info.start, alignment: 8) {
            embedding = shared
            embeddingOffset = offset
        } else {
            embedding = try embedFile.withTensor(embedName) { _, raw in
                guard let b = ctx.buffer(bytes: raw) else { throw MetalEngineError.commandBufferFailed }
                return b
            }
            embeddingOffset = 0
        }
        if quantizedHead {
            let cache = HeadCache(file: embeddingURL, rows: config.vocabSize, cols: config.hiddenSize)
            let buffers: (MTLBuffer, MTLBuffer, MTLBuffer)
            if let hit = cache?.read(ctx) {
                buffers = hit
            } else {
                buffers = try embedFile.withTensor(embedName) { _, raw in
                    try NVFP4Matrix.packHead(ctx, bf16: raw, rows: config.vocabSize, cols: config.hiddenSize)
                }
                try? cache?.write(buffers)
            }
            fastHead = try NVFP4Linear(ctx, rows: config.vocabSize, cols: config.hiddenSize, buffers: buffers)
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
        media: MediaFeatures? = nil,
        suppressing: [UInt32] = []
    ) throws -> [Float] {
        precondition(!tokenIDs.isEmpty)
        let capacity = session?.maxContext ?? LFM3Session.supportedContext
        let position = session?.position ?? 0
        guard tokenIDs.count <= capacity - position else {
            throw MetalEngineError.contextLimitExceeded(capacity)
        }
        let end = position + tokenIDs.count
        if end > 4096, config.headDim != 128 { throw MetalEngineError.unsupportedLongContext }
        let activeSession = if let session {
            session
        } else if end > 4096 {
            try LFM3Session(engine: self, maxContext: end)
        } else {
            nil as LFM3Session?
        }
        if let activeSession { precondition(activeSession.engine === self) }
        let batchSize = LFM3Session.prefillBatchSize
        guard let activeSession, tokenIDs.count > batchSize,
              activeSession.maxContext > 4096 || activeSession.slidingCacheMask != .max else {
            return try forwardChunk(tokenIDs: tokenIDs, dump: dump, session: activeSession,
                                    argmaxOnly: argmaxOnly, media: media, suppressing: suppressing)
        }

        // Full-attention rows only append. Preserve any state this operation
        // could overwrite, so a failed append can be retried on the same session.
        var mutable = activeSession.convHistory.compactMap { $0 }
        if position > 0, activeSession.slidingCacheMask != UInt32.max {
            for (index, layer) in layers.enumerated() where layer.type == "sliding_attention" {
                mutable.append(activeSession.kCache[index]!)
                mutable.append(activeSession.vCache[index]!)
            }
        }
        let histories = mutable.map { ($0, Data(bytes: $0.contents(), count: $0.length)) }
        var output: [Float] = []
        var gpuSeconds = 0.0
        var profiledOps: [(String, Double)] = []
        var layerTimes: [Double] = []
        do {
            for first in stride(from: 0, to: tokenIDs.count, by: batchSize) {
                let last = min(first + batchSize, tokenIDs.count)
                output = try forwardChunk(tokenIDs: Array(tokenIDs[first..<last]), dump: dump,
                                          session: activeSession,
                                          argmaxOnly: last < tokenIDs.count || argmaxOnly,
                                          media: media?.slice(first..<last, width: config.hiddenSize),
                                          suppressing: last == tokenIDs.count ? suppressing : [],
                                          finalLogits: last == tokenIDs.count, remainingRows: tokenIDs.count - last)
                gpuSeconds += lastGPUSeconds
                profiledOps.append(contentsOf: opLog)
                layerTimes.append(contentsOf: perLayerSeconds)
            }
        } catch {
            activeSession.position = position
            for (buffer, data) in histories {
                data.copyBytes(to: buffer.contents().assumingMemoryBound(to: UInt8.self), count: data.count)
            }
            throw error
        }
        lastGPUSeconds = gpuSeconds
        opLog = profiledOps
        perLayerSeconds = layerTimes
        return output
    }

    /// The CPU depth decoder consumes the normalized hidden state. The Metal
    /// decoder encodes its first reveal in place and needs no host array.
    func speechHidden(_ ids: [Int], session: LFM3Session, feedback: [Float]? = nil,
                      depth: SpeechDepth? = nil, overlapping: (() throws -> Void)? = nil) throws -> [Float] {
        guard !ids.isEmpty, session.engine === self, ids.count <= session.maxContext - session.position,
              ids.allSatisfy({ (0..<config.vocabSize).contains($0) }),
              feedback == nil || (ids.count == 1 && feedback?.count == config.hiddenSize) else {
            throw SpeechError.invalidInput
        }
        let media = feedback.map { MediaFeatures(startRow: 0, rows: 1, values: $0) }
        return try forwardChunk(tokenIDs: ids, dump: nil, session: session, argmaxOnly: false,
                                media: media, suppressing: [], hiddenOnly: true, depth: depth, overlapping: overlapping)
    }

    private func forwardChunk(
        tokenIDs: [Int], dump: ((String, [Float]) -> Void)?, session: LFM3Session?,
        argmaxOnly: Bool, media: MediaFeatures?, suppressing: [UInt32], finalLogits: Bool = true,
        remainingRows: Int = 0, hiddenOnly: Bool = false,
        depth: SpeechDepth? = nil, overlapping: (() throws -> Void)? = nil,
        admission: AdmissionProgress? = nil
    ) throws -> [Float] {
        defer { ctx.discardBatch() }
        let h = config.hiddenSize
        poolIndex = 0
        let firstLayer = admission?.paused?.layer ?? 0
        let endLayer = admission == nil ? layers.count : min(firstLayer + 8, layers.count)
        let hidden: MTLBuffer
        if let paused = admission?.paused {
            hidden = paused.hidden
        } else if endLayer < layers.count {
            // Other rows can reuse every scratch slot while this request yields.
            guard let buffer = ctx.device.makeBuffer(length: tokenIDs.count * h * MemoryLayout<Float>.stride,
                                                     options: .storageModeShared) else {
                throw MetalEngineError.commandBufferFailed
            }
            hidden = buffer
        } else {
            hidden = try scratch(tokenIDs.count * h)
        }
        // Keep input lookup and the forward pass in one command buffer when
        // intermediate values are not being read by the profiling paths.
        let batched = dump == nil
        let environment = ProcessInfo.processInfo.environment
        let perLayer = batched && !hiddenOnly && environment["METAL_PER_LAYER"] == "1"
        perOp = batched && environment["METAL_PER_OP"] == "1"
        opLog = []
        perLayerSeconds = []
        if batched && !perLayer { try ctx.beginBatch() }
        if firstLayer == 0 {
            let idsBuf = try scratch(tokenIDs.count)
            let ids = idsBuf.contents().assumingMemoryBound(to: UInt32.self)
            for (index, token) in tokenIDs.enumerated() { ids[index] = UInt32(token) }

            let mediaBuffers = try (media?.spans ?? []).map { span in
                guard let buffer = ctx.buffer(span.values) else { throw MetalEngineError.commandBufferFailed }
                return (span, buffer)
            }

            try ctx.run(ctx.pipeline("embed_lookup", in: "lfm3_ops"),
                        buffers: [(embedding, embeddingOffset, 0), (idsBuf, 0, 1), (hidden, 0, 2)],
                        constants: [(UInt32(h), 3)], threads: tokenIDs.count * h)
            for (span, buffer) in mediaBuffers {
                try run("copy_rows", buffers: [(buffer, 0), (hidden, 1)],
                        constants: [(UInt32(span.startRow), 2), (UInt32(h), 3), (UInt32(span.rows), 4)],
                        threads: span.rows * h)
            }
        }
        var prefixCommand: MTLCommandBuffer?
        defer { prefixCommand?.waitUntilCompleted() }
        func finish(overlapping work: (() throws -> Void)? = nil) throws -> Double {
            let elapsed = try ctx.endBatch(overlapping: work)
            guard let prefix = prefixCommand else { return elapsed }
            prefix.waitUntilCompleted()
            prefixCommand = nil
            if let error = prefix.error { throw error }
            return elapsed + max(0, prefix.gpuEndTime - prefix.gpuStartTime)
        }
        for i in firstLayer..<endLayer {
            let layer = layers[i]
            if (depth != nil || tokenIDs.count > 1), batched, !perLayer, !perOp,
               i == firstLayer + (admission == nil ? 3 : 2) {
                prefixCommand = try ctx.submitPrefix()
                try ctx.beginBatch()
            }
            // Hidden occupies slot 0. Layer intermediates stay on the GPU
            // and can be reused by subsequent serial dispatches.
            poolIndex = 1
            if i == layers.count - 2, endLayer == layers.count, tokenIDs.count >= 96,
               layer.type == "full_attention", layers[i + 1].type == "conv",
               let session, session.fullAttentionCache == .int8, h == 2048,
               config.convLCache == 7, config.headDim == 128, config.numKVHeads == 4,
               ctx.device.supportsFamily(.apple10), dump == nil, !perLayer, !perOp,
               !hiddenOnly, depth == nil {
                try finishPrefill(hidden, session: session, tokens: tokenIDs.count,
                                  remaining: remainingRows, finalLogits: finalLogits)
                break
            }
            if perLayer { try ctx.beginBatch() }
            try apply(layer, index: i, hidden: hidden, tokens: tokenIDs.count, dump: dump, session: session,
                      stateOnly: !finalLogits && i == layers.count - 1 && dump == nil && !perOp && !perLayer)
            if perLayer { perLayerSeconds.append(try ctx.endBatch()) }
        }
        if endLayer < layers.count {
            lastGPUSeconds = batched && !perLayer ? try finish() : perLayerSeconds.reduce(0, +)
            admission?.paused = (endLayer, hidden)
            return []
        }
        admission?.paused = nil
        if !finalLogits {
            lastGPUSeconds = batched && !perLayer ? try finish() : perLayerSeconds.reduce(0, +)
            if let session { session.position += tokenIDs.count }
            return []
        }
        poolIndex = 1
        if batched && !perLayer {
            // Final norm + LM head in the same command buffer: no readback.
            let hbuf = try scratch(h)
            let epsBuf = try scalarBuffer(config.normEps)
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
            if hiddenOnly {
                try depth?.prepare(hbuf)
                lastGPUSeconds = try finish(overlapping: overlapping)
                session?.position += tokenIDs.count
                return depth == nil ? read(hbuf, count: h) : []
            }
            let outBuf = try scratch(config.vocabSize)
            if let fastHead {
                try fastHead.run(ctx, x: hbuf, y: outBuf)
            } else {
                try runBF16Head(hbuf, into: outBuf)
            }
            if argmaxOnly {
                let selected = try encodeArgmax(outBuf, suppressing: suppressing)
                lastGPUSeconds = try finish()
                if let session { session.position += tokenIDs.count }
                let index = read(selected, count: 2)[1]
                return [suppressing.isEmpty ? max(0, index) : index]
            }
            lastGPUSeconds = try finish()
            if let session { session.position += tokenIDs.count }
            return read(outBuf, count: config.vocabSize)
        }
        if batched && !perLayer { lastGPUSeconds = try finish() }
        if let session { session.position += tokenIDs.count }
        let out = read(hidden, count: tokenIDs.count * h)
        var last = Array(out[(tokenIDs.count - 1) * h ..< tokenIDs.count * h])
        last = rmsNorm(last, embeddingNorm, eps: config.normEps)
        let logits = try logitsGPU(last)
        guard argmaxOnly else { return logits }
        let suppressed = Set(suppressing)
        var best = -Float.infinity
        var index = suppressing.isEmpty ? 0 : -1
        for (i, value) in logits.enumerated() where !suppressed.contains(UInt32(i)) {
            if value > best {
                best = value
                index = i
            }
        }
        return [Float(index)]
    }

    private var cachedSuppression: (ids: [UInt32], buffer: MTLBuffer)?

    private func encodeArgmax(_ logits: MTLBuffer, suppressing: [UInt32], row: Int = 0) throws -> MTLBuffer {
        if cachedSuppression?.ids != suppressing {
            guard let buffer = ctx.buffer(suppressing.isEmpty ? [0] : suppressing) else {
                throw MetalEngineError.commandBufferFailed
            }
            cachedSuppression = (suppressing, buffer)
        }
        guard let suppressed = cachedSuppression?.buffer else {
            throw MetalEngineError.commandBufferFailed
        }
        let tileCount = (config.vocabSize + 1023) / 1024
        let tiles = try scratch(tileCount * 2)
        let result = try scratch(2)
        try ctx.runGroups(ctx.pipeline("argmax_logit_tiles", in: "lfm3_ops"),
                buffers: [(logits, row * config.vocabSize * 4, 0), (tiles, 0, 1), (suppressed, 0, 3)],
                constants: [(UInt32(config.vocabSize), 2), (UInt32(suppressing.count), 4)],
                groups: tileCount, threadsPerGroup: 128)
        try run("argmax_reduce_tiles", buffers: [(tiles, 0), (result, 1)],
                constants: [(UInt32(tileCount), 2)], groups: 1, threadsPerGroup: 1)
        return result
    }

    /// Tied LM head on the GPU: BF16 embedding rows dotted with `h`.
    private func logitsGPU(_ h: [Float]) throws -> [Float] {
        let vocab = config.vocabSize
        let hb = try buffer(h)
        let out = try scratch(vocab)
        if let fastHead {
            try fastHead.run(ctx, x: hb, y: out)
        } else {
            try runBF16Head(hb, into: out)
        }
        return read(out, count: vocab)
    }

    private func runBF16Head(_ h: MTLBuffer, into logits: MTLBuffer, row: Int = 0) throws {
        let name = embeddingOffset.isMultiple(of: 16) ? "lm_head_bf16_tg" : "lm_head_bf16_tg_align8"
        try ctx.runGroups(ctx.pipeline(name, in: "lfm3_ops"),
                          buffers: [(embedding, embeddingOffset, 0), (h, row * config.hiddenSize * 4, 1), (logits, row * config.vocabSize * 4, 2)],
                          constants: [(UInt32(config.hiddenSize), 3)], groups: config.vocabSize, threadsPerGroup: 128)
    }

    // MARK: - Layer

    /// Only the last prompt row supplies logits. LFM3 ends in a seven-tap
    /// convolution, so earlier rows of the preceding full attention layer
    /// contribute only K/V. Keep a full 32-row TensorOps tile for the tail.
    /// If later input overwrites the history before logits are requested,
    /// this chunk needs no convolution at all. Never advance session.position
    /// here: the caller commits the entire chunk after GPU completion.
    private func finishPrefill(_ hidden: MTLBuffer, session: LFM3Session, tokens: Int,
                               remaining: Int, finalLogits: Bool) throws {
        let index = layers.count - 2
        let layer = layers[index]
        guard let k = layer.kProj, let v = layer.vProj, let norm = layer.kNorm,
              let keys = session.kCache[index], let values = session.vCache[index] else {
            throw MetalEngineError.commandBufferFailed
        }
        let tail = remaining >= config.convLCache ? 0 : 32
        let prefix = tokens - tail
        let h = config.hiddenSize, kv = config.numKVHeads
        let x = try scratch(prefix * h)
        try rmsRows(x: hidden, w: layer.operatorNorm, out: x, rows: prefix, n: h)
        let packed = try prefillActivation(x, cols: h, tokens: prefix)
        let rawK = try projectMPP(k, packed: packed, tokens: prefix)
        let rawV = try projectMPP(v, packed: packed, tokens: prefix)
        let rotated = try scratch(prefix * kv * config.headDim)
        try rotateKeys(rawK, norm: norm, into: rotated, tokens: prefix, start: session.position,
                       theta: config.fullRopeTheta, pairs: Int(Float(config.headDim) * config.fullPartialRotary) / 2)
        try storeInt8(rotated, in: keys, first: session.position * kv, count: prefix * kv)
        try storeInt8(rawV, in: values, first: session.position * kv, count: prefix * kv)
        guard tail > 0 else { return }

        // Prefix temporaries are dead. Keep only slot 1 across the last two layers.
        poolIndex = 1
        let rows = try scratch(tail * h)
        try copyRows(hidden, prefix, into: rows, width: h, count: tail)
        try apply(layer, index: index, hidden: rows, tokens: tail, dump: nil,
                  session: session, rowOffset: prefix)
        poolIndex = 2
        try apply(layers[index + 1], index: index + 1, hidden: rows, tokens: tail, dump: nil,
                  session: session, stateOnly: !finalLogits)
        if finalLogits {
            try copyRows(rows, tail - 1, into: hidden, width: h, destination: tokens - 1)
        }
    }

    private func sequenceOperator(
        _ layer: GPULayer, index: Int, normed: MTLBuffer, tokens: Int,
        dump: ((String, [Float]) -> Void)?, session: LFM3Session?, prepared: Bool, rowOffset: Int = 0
    ) throws -> MTLBuffer {
        let startPos = (session?.position ?? 0) + rowOffset
        var op: MTLBuffer
        if layer.type == "conv" {
            if let session {
                op = try convCached(layer, normed, tokens, history: session.convHistory[index]!)
            } else {
                op = try conv(layer, normed, tokens, dump: dump)
            }
        } else {
            if let session {
                let precision: LFM3Session.FullAttentionCache = layer.type == "full_attention"
                    ? session.fullAttentionCache : .float32
                op = try attentionCached(layer, normed, tokens, startPos: startPos,
                                         extended: session.maxContext > 4096, precision: precision,
                                         cacheMask: layer.type == "sliding_attention" ? session.slidingCacheMask : .max,
                                         k: session.kCache[index]!, v: session.vCache[index]!, prepared: prepared)
            } else {
                op = try attention(layer, normed, tokens)
            }
        }
        return op
    }

    private func apply(
        _ layer: GPULayer, index: Int, hidden: MTLBuffer, tokens: Int,
        dump: ((String, [Float]) -> Void)?, session: LFM3Session? = nil,
        prompts: [(LFM3Session, Int)] = [], prepared: Bool = false,
        preparedNorm: MTLBuffer? = nil, stateOnly: Bool = false, rowOffset: Int = 0
    ) throws {
        let scratchStart = poolIndex
        let h = config.hiddenSize
        let normed = try preparedNorm ?? scratch(tokens * h)
        if preparedNorm == nil {
            try rmsRows(x: hidden, w: layer.operatorNorm, out: normed, rows: tokens, n: h)
        }
        dump?("\(index).normed", read(normed, count: tokens * h))

        var op: MTLBuffer
        if prompts.isEmpty {
            op = try sequenceOperator(layer, index: index, normed: normed, tokens: tokens,
                                      dump: dump, session: session, prepared: prepared, rowOffset: rowOffset)
        } else {
            // Only row-local operations may share the packed prompt dimension.
            // Keep each convolution history, attention window and RoPE origin separate.
            op = try scratch(tokens * h)
            let base = poolIndex
            var start = 0
            for (request, length) in prompts {
                poolIndex = base
                let input = try scratch(length * h)
                try copyRows(normed, start, into: input, width: h, count: length)
                let result = try sequenceOperator(layer, index: index, normed: input, tokens: length,
                                                  dump: nil, session: request, prepared: false)
                try copyRows(result, 0, into: op, width: h, destination: start, count: length)
                start += length
            }
            poolIndex = base
        }
        // On intermediate chunks the last layer only needs to update its
        // history. Its FFN changes neither KV nor the convolution state.
        if stateOnly { return }
        dump?("\(index).op", read(op, count: tokens * h))

        let ffnIn: MTLBuffer
        if preparedNorm != nil, let post = layer.postOperatorNorm {
            ffnIn = try scratch(h)
            try fusedResidualNorm(op, post, hidden, layer.ffnNorm, ffnIn)
        } else {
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

            // Serial dispatches have consumed the operator output. Reuse
            // those slots for the feed-forward branch, keeping hidden live.
            if tokens > 1 { poolIndex = scratchStart }
            ffnIn = try scratch(tokens * h)
            try rmsRows(x: hidden, w: layer.ffnNorm, out: ffnIn, rows: tokens, n: h)
        }
        dump?("\(index).ffn_in", read(ffnIn, count: tokens * h))
        try mark("\(index).ffn_norm")

        let f = config.intermediateSize
        let act: MTLBuffer
        var downOutput: MTLBuffer?
        if tokens == 1, dump == nil, h == 2048, f == 7680, ctx.device.supportsFamily(.apple10) {
            act = try scratch(f)
            let a = layer.w1.mppBuffers
            let b = layer.w3.mppBuffers
            let paired = ctx.projectionLayout != .standard
            let kernel = paired ? "gemv_nvfp4_swiglu_pair" : "gemv_nvfp4_swiglu"
            let rowsPerGroup = paired ? 8 : 4
            try ctx.runGroups(ctx.pipeline(kernel, in: "nvfp4_gemv"),
                buffers: [(a.packed, 0), (a.scales, 1), (a.global, 2), (ffnIn, 3), (act, 4),
                          (b.packed, 7), (b.scales, 8), (b.global, 9)],
                constants: [(UInt32(f), 5), (UInt32(h), 6)],
                groups: f / rowsPerGroup, threadsPerGroup: 128)
            try mark("\(index).w1w3")
        } else if tokens > 1 {
            let packed = try prefillActivation(ffnIn, cols: h, tokens: tokens)
            // For short prompts the extra live accumulator costs more than the
            // saved traffic. Fuse only the measured M5 prefill shapes.
            if (97...512).contains(tokens), h == 2048, f == 7680, ctx.device.supportsFamily(.apple10) {
                // Reserve the smaller result first. The large SwiGLU activation
                // can then reuse the slot for the 3-way convolution projection.
                downOutput = try scratch(((tokens + 31) / 32 * 32) * h)
                act = try projectMPP(layer.w1, packed: packed, tokens: tokens, swigluUp: layer.w3)
                try mark("\(index).w1w3")
            } else {
                let a = try projectMPP(layer.w1, packed: packed, tokens: tokens)
                let b = try projectMPP(layer.w3, packed: packed, tokens: tokens)
                try mark("\(index).w1w3")
                let packedCount = ((tokens + 31) / 32 * 32) * f
                act = try scratch(packedCount / 2)
                try run("swiglu_bf16", buffers: [(a, 0), (b, 1), (act, 2)],
                        constants: [(UInt32(tokens * f), 3)], threads: packedCount)
            }
        } else {
            let a = try scratch(f)
            let b = try scratch(f)
            try layer.w1.run(ctx, x: ffnIn, y: a)
            try layer.w3.run(ctx, x: ffnIn, y: b)
            try mark("\(index).w1w3")
            act = try scratch(f)
            try elementwise("swiglu", a, b, act, count: f)
        }
        let ffn: MTLBuffer
        if tokens > 1 {
            ffn = try projectMPP(layer.w2, packed: act, tokens: tokens, into: downOutput)
        } else {
            ffn = try scratch(h)
            try layer.w2.run(ctx, x: act, y: ffn)
        }
        try mark("\(index).w2")
        dump?("\(index).ffn", read(ffn, count: tokens * h))

        if let preparedNorm, let post = layer.postFFNNorm {
            let next = index + 1 < layers.count ? layers[index + 1].operatorNorm : embeddingNormBuffer
            try fusedResidualNorm(ffn, post, hidden, next, preparedNorm)
        } else if dump != nil {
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
        let gated = try scratch(tokens * h)
        let workspace = poolIndex
        let tensorPrefill = tokens >= 32 && ctx.device.supportsFamily(.apple10)
            && [inProj, outProj].allSatisfy { $0.rows % 32 == 0 && $0.cols % 64 == 0 }
        let proj: MTLBuffer
        if tensorPrefill {
            proj = try projectMPP(inProj, x: x, tokens: tokens)
        } else if tokens > 1 {
            proj = try scratch(tokens * 3 * h)
            try inProj.runTokens(ctx, x: x, tokens: tokens, y: proj)
        } else {
            proj = try scratch(3 * h)
            try inProj.run(ctx, x: x, y: proj)
        }
        try run("conv_chunk",
                buffers: [(proj, 0), (history, 1), (kernel, 2), (gated, 3)],
                constants: [(UInt32(tokens), 4), (UInt32(h), 5), (UInt32(config.convLCache), 6)],
                threads: h * ((tokens + 7) / 8))
        if tensorPrefill {
            poolIndex = workspace
            return try projectMPP(outProj, x: gated, tokens: tokens)
        }
        let out = try scratch(tokens * h)
        if tokens > 1 {
            try outProj.runTokens(ctx, x: gated, tokens: tokens, y: out)
        } else {
            try outProj.run(ctx, x: gated, y: out)
        }
        return out
    }

    private func rotateKeys(_ k: MTLBuffer, norm: MTLBuffer, into output: MTLBuffer,
                            tokens: Int, start: Int, theta: Float, pairs: Int,
                            row: Int = 0, destination: Int = 0, mask: UInt32 = .max) throws {
        let kv = config.numKVHeads, d = config.headDim
        try run("norm_rope_heads",
                buffers: [(norm, 1), (output, 2)], slices: [(k, row * kv * d * 4, 0)],
                constants: [(UInt32(kv), 3), (UInt32(d), 4), (UInt32(pairs), 7),
                            (UInt32(start), 8), (UInt32(kv), 9), (UInt32(destination), 10), (mask, 11)],
                floats: [(config.normEps, 5), (theta, 6)], groups: tokens * kv, threadsPerGroup: 128)
    }

    /// Attention path reading/writing the KV cache, shared by prefill and decode.
    private func attentionCached(
        _ layer: GPULayer, _ x: MTLBuffer, _ tokens: Int, startPos: Int, extended: Bool, precision: LFM3Session.FullAttentionCache,
        cacheMask: UInt32, k kCache: MTLBuffer, v vCache: MTLBuffer,
        batch: BatchProjections? = nil, row: Int = 0, prepared: Bool = false
    ) throws -> MTLBuffer {
        let cfg = config
        let h = cfg.hiddenSize
        let heads = cfg.numHeads, kvHeads = cfg.numKVHeads, d = cfg.headDim
        guard let qP = layer.qProj, let kP = layer.kProj, let vP = layer.vProj,
              let oP = layer.oProj, let gP = layer.gateProj,
              let qN = layer.qNorm, let kN = layer.kNorm else {
            throw MetalEngineError.commandBufferFailed
        }
        let combined = prepared && tokens == 1 && batch == nil && h == 2048 && d == 128
            && heads == 16 && kvHeads == 4 && ctx.device.supportsFamily(.apple10)
            && qP.rows == h && kP.rows == 512 && vP.rows == 512 && gP.rows == heads
            && qP.cols == h && kP.cols == h && vP.cols == h && gP.cols == h
            && (precision == .int8 || (layer.type == "sliding_attention" && cacheMask != .max))
        let q: MTLBuffer
        let k: MTLBuffer
        let compact = precision != .float32
        let width = kvHeads * d
        // Bind the row of each shared projection directly. Split attention
        // uses its own local gate row, so keep the copy for that path.
        let sliding = layer.type == "sliding_attention"
        let visible = sliding ? min(startPos + 1, cfg.slidingWindow) : startPos + 1
        let directRows = !compact && visible + tokens - 1 < 256 ? batch : nil
        let gate = try directRows?.gate ?? scratch(tokens * heads)
        let qr = try scratch(tokens * heads * d)
        let workspace = poolIndex
        let slidingCache = cacheMask != .max
        let keyOutput = compact ? try scratch(tokens * width) : kCache
        let kvStart = compact ? 0 : startPos
        let valueOutput = compact || slidingCache ? try scratch(tokens * width) : vCache
        let valueStart = slidingCache ? 0 : kvStart
        try mark("attn_in")
        let tensorPrefill = tokens >= 32 && ctx.device.supportsFamily(.apple10)
            && [qP, kP, vP, oP].allSatisfy { $0.rows % 32 == 0 && $0.cols % 64 == 0 }
        if tensorPrefill {
            let packed = try prefillActivation(x, cols: h, tokens: tokens)
            q = try projectMPP(qP, packed: packed, tokens: tokens)
            k = try projectMPP(kP, packed: packed, tokens: tokens)
            let v = try projectMPP(vP, packed: packed, tokens: tokens)
            // TensorOps writes complete 32-row tiles. Copy only valid cache rows.
            try run("copy_rows", buffers: [(v, 0), (valueOutput, 1)],
                    constants: [(UInt32(valueStart), 2), (UInt32(kvHeads * d), 3), (UInt32(tokens), 4)],
                    threads: tokens * kvHeads * d)
            try gP.runTokens(ctx, x: x, tokens: tokens, y: gate)
        } else if let batch {
            q = batch.q
            k = batch.k
            try copyRows(batch.v, row, into: valueOutput, width: width, destination: valueStart, count: tokens)
            if directRows == nil { try copyRows(batch.gate, row, into: gate, width: heads) }
        } else if tokens > 1 {
            q = try scratch(tokens * heads * d)
            k = try scratch(tokens * kvHeads * d)
            try qP.runTokens(ctx, x: x, tokens: tokens, y: q)
            try kP.runTokens(ctx, x: x, tokens: tokens, y: k)
            try vP.runTokens(ctx, x: x, tokens: tokens, y: valueOutput, yOffset: valueStart * width * 4)
            try gP.runTokens(ctx, x: x, tokens: tokens, y: gate)
        } else {
            q = try scratch(heads * d)
            k = try scratch(kvHeads * d)
            if combined {
                let a = qP.mppBuffers, b = kP.mppBuffers, c = vP.mppBuffers, g = gP.mppBuffers
                try ctx.runGroups(ctx.pipeline("project_qkvg", in: "nvfp4_gemv"),
                    buffers: [(x,0), (a.packed,1), (a.scales,2), (a.global,3), (q,4),
                              (b.packed,5), (b.scales,6), (b.global,7), (k,8),
                              (c.packed,9), (c.scales,10), (c.global,11), (valueOutput,12),
                              (g.packed,13), (g.scales,14), (g.global,15), (gate,16)],
                    groups: (h + 2 * width + heads) / 4, threadsPerGroup: 128)
            } else {
                try qP.run(ctx, x: x, y: q)
                try kP.run(ctx, x: x, y: k)
                try vP.run(ctx, x: x, y: valueOutput, yOffset: valueStart * width * 4)
                try gP.run(ctx, x: x, y: gate)
            }
        }
        // attention_cache applies the sigmoid to the gate itself.

        let theta = sliding ? cfg.slidingRopeTheta : cfg.fullRopeTheta
        let rotated = sliding ? d / 2 : Int(Float(d) * cfg.fullPartialRotary) / 2
        if combined {
            try run("prepare_qkv", library: "lfm3_prepare", buffers: [(q,0), (k,1), (valueOutput,2), (qN,3), (kN,4),
                                            (qr,5), (keyOutput,6), (vCache,7), (kCache,8)],
                    constants: [(UInt32(rotated),9), (UInt32(startPos),10), (cacheMask,11)],
                    floats: [(cfg.normEps,12),(theta,13)], groups: 24, threadsPerGroup: 128)
        } else {
            try run("norm_rope_heads",
                    buffers: [(qN, 1), (qr, 2)], slices: [(q, row * heads * d * 4, 0)],
                    constants: [
                        (UInt32(heads), 3), (UInt32(d), 4), (UInt32(rotated), 7),
                        (UInt32(startPos), 8), (UInt32(heads), 9), (UInt32(0), 10), (UInt32.max, 11),
                    ],
                    floats: [(cfg.normEps, 5), (theta, 6)],
                    groups: tokens * heads, threadsPerGroup: 128)
            try rotateKeys(k, norm: kN, into: keyOutput, tokens: tokens, start: startPos,
                           theta: theta, pairs: rotated, row: row, destination: kvStart, mask: cacheMask)
            if slidingCache {
                try run("copy_sliding_cache_rows", buffers: [(valueOutput, 0), (vCache, 1)],
                        constants: [(UInt32(startPos), 2), (UInt32(width), 3), (cacheMask, 4)],
                        threads: tokens * width)
            } else if precision == .int8 {
                try storeInt8(keyOutput, in: kCache, first: startPos * kvHeads, count: tokens * kvHeads)
                try storeInt8(valueOutput, in: vCache, first: startPos * kvHeads, count: tokens * kvHeads)
            } else if precision == .float16 {
                let end = startPos + tokens
                let padded = (end + 63) / 64 * 64 - startPos
                try storeHalf(keyOutput, in: kCache, first: startPos * width,
                              count: tokens * width, padded: padded * width)
                try storeHalf(valueOutput, in: vCache, first: startPos * width,
                              count: tokens * width, padded: padded * width)
            }
        }
        try mark("qk norm+rope")

        // The rotated query and gate are the only live temporaries after
        // the cache write. Reuse projection slots for attention and packing.
        if tensorPrefill { poolIndex = workspace }
        let attn = try directRows?.result ?? scratch(tokens * heads * d)
        let attentionScratch = poolIndex
        let largest = sliding ? min(startPos + tokens, cfg.slidingWindow) : startPos + tokens
        let apple10 = ctx.device.supportsFamily(.apple10)
        let tiled = tokens >= 128 && startPos + tokens >= 512
        if d == 128, tokens >= 32, apple10, #available(macOS 26.0, *),
           tiled || (!sliding && (compact || largest > 4096 || (extended && tokens >= 128))) {
            try longPrefillAttention(qr, keys: kCache, values: vCache, gate: gate, into: attn,
                                     tokens: tokens, start: startPos, heads: heads, kvHeads: kvHeads,
                                     precision: precision, window: sliding ? cfg.slidingWindow : 0, mask: cacheMask)
        } else if compact || largest > 4096 || (tokens == 1 && d == 128 && visible >= 256 && apple10) {
            let partialScratch = poolIndex
            for row in 0..<tokens {
                poolIndex = partialScratch
                let end = startPos + row + 1
                let count = sliding ? min(end, cfg.slidingWindow) : end
                try splitCachedAttention(qr, keys: kCache, values: vCache, gate: gate, into: attn,
                                         heads: heads, kvHeads: kvHeads, first: end - count,
                                         count: count, row: row, precision: precision, cacheMask: cacheMask)
            }
        } else {
            try run("attention_cache",
                    buffers: [(qr, 0), (kCache, 1), (vCache, 2)],
                    slices: [(gate, directRows != nil ? row * heads * 4 : 0, 3),
                             (attn, directRows != nil ? row * heads * d * 4 : 0, 4)],
                    constants: [
                        (UInt32(tokens), 5), (UInt32(startPos), 6), (UInt32(heads), 7),
                        (UInt32(kvHeads), 8), (UInt32(d), 9), (UInt32(sliding ? 1 : 0), 11),
                        (UInt32(cfg.slidingWindow), 12),
                        ((tokens == 1 || batch != nil) && d == 128 && apple10 ? 1 : 0, 13), (cacheMask, 14),
                    ],
                    floats: [(1 / sqrtf(Float(d)), 10)],
                    groups: tokens * heads, threadsPerGroup: 128)
        }
        try mark("attention")
        if tensorPrefill {
            poolIndex = attentionScratch
            let out = try projectMPP(oP, x: attn, tokens: tokens)
            try mark("o_proj")
            return out
        }
        if let batch {
            if directRows == nil { try copyRows(attn, 0, into: batch.result, width: heads * d, destination: row) }
            return batch.result
        }
        let out = try scratch(tokens * h)
        if tokens > 1 {
            try oP.runTokens(ctx, x: attn, tokens: tokens, y: out)
        } else {
            try oP.run(ctx, x: attn, y: out)
        }
        try mark("o_proj")
        return out
    }

    private func attentionTile(_ count: Int, paired: Bool) -> Int {
        paired ? 512 : (count <= 256 ? 128 : (count <= 4096 ? 64 : 256))
    }

    private func splitCachedAttention(
        _ query: MTLBuffer, keys: MTLBuffer, values: MTLBuffer, gate: MTLBuffer, into output: MTLBuffer,
        heads: Int, kvHeads: Int, first: Int, count: Int, row: Int, precision: LFM3Session.FullAttentionCache, cacheMask: UInt32
    ) throws {
        let pair = precision != .float32 && (heads / kvHeads).isMultiple(of: 2) && count >= 8192
        // On M5 the 16:4 INT8 path can share K/V loads once the 64-position
        // tiles begin. Keep tile selection independent to preserve reduction order.
        let quad = precision == .int8 && (heads / kvHeads).isMultiple(of: 4)
            && (pair || (heads == 16 && kvHeads == 4 && count > 256))
            && ctx.device.supportsFamily(.apple10)
        let queriesPerGroup = quad ? 4 : (pair ? 2 : 1)
        let tile = attentionTile(count, paired: pair)
        let tiles = (count + tile - 1) / tile
        let partial = try scratch(heads * tiles * 128)
        let stats = try scratch(heads * tiles * 2)
        let offset = row * heads * 128 * MemoryLayout<Float>.stride
        let kernel: String
        let library: String
        switch precision {
        case .int8:
            kernel = quad ? "attention_gqa4_q8" : (pair ? "attention_gqa_q8" : "attention_q8")
            library = "lfm3_gqa"
        case .float16:
            kernel = pair ? "attention_gqa_f16" : "attention_split_f16"
            library = pair ? "lfm3_gqa" : "lfm3_ops"
        case .float32:
            kernel = cacheMask == .max ? "attention_split_online" : "attention_split_sliding"
            library = "lfm3_ops"
        }
        let constants = [(UInt32(heads), 5), (UInt32(kvHeads), 6), (UInt32(first), 7),
                         (UInt32(count), 8), (UInt32(tile), 9)]
        try ctx.runGroups(ctx.pipeline(kernel, in: library),
                          buffers: [(query, offset, 0), (keys, 0, 1), (values, 0, 2), (partial, 0, 3), (stats, 0, 4)],
                          constants: cacheMask == .max ? constants : constants + [(cacheMask, 10)],
                          groups: heads * tiles / queriesPerGroup, threadsPerGroup: 128)
        try ctx.runGroups(ctx.pipeline("attention_split_reduce", in: "lfm3_ops"),
                          buffers: [(partial, 0, 0), (stats, 0, 1),
                                    (gate, row * heads * MemoryLayout<Float>.stride, 2), (output, offset, 3)],
                          constants: [(UInt32(heads), 4), (UInt32(tiles), 5)],
                          groups: heads, threadsPerGroup: 32)
    }

    private func longPrefillAttention(
        _ query: MTLBuffer, keys: MTLBuffer, values: MTLBuffer, gate: MTLBuffer, into output: MTLBuffer,
        tokens: Int, start: Int, heads: Int, kvHeads: Int, precision: LFM3Session.FullAttentionCache,
        window: Int, mask: UInt32
    ) throws {
        let paddedQueries = (tokens + 15) / 16
        let queryWidth = heads * 128
        let kvWidth = kvHeads * 128
        let first = window > 0 ? max(0, start - window + 1) : 0
        let kvRows = start + tokens - first
        let paddedKV = (kvRows + 63) / 64 * 64
        let query16 = try scratch(paddedQueries * 16 * queryWidth / 2)
        try storeHalf(query, in: query16, first: 0, count: tokens * queryWidth,
                      padded: paddedQueries * 16 * queryWidth)
        // Expand at most one band of compact full-attention history. Reuse
        // the same two buffers and carry the online softmax across dispatches.
        let band = 4096
        if precision == .int8 && kvRows > band {
            precondition(window == 0 && first == 0)
            let keys16 = try scratch(band * kvWidth / 2)
            let values16 = try scratch(band * kvWidth / 2)
            let state = try scratch(paddedQueries * 16 * heads * 2)
            let attention = try ctx.pipeline("attention_prefill_banded", in: "lfm3_prefill", metal4: true)
            for origin in stride(from: 0, to: kvRows, by: band) {
                let count = min(band, kvRows - origin) * kvWidth
                let padded = min(band, paddedKV - origin) * kvWidth
                let offset = Int8KV.byteCount(heads: origin * kvHeads)
                try unpackInt8(keys, into: keys16, count: count, padded: padded, offset: offset)
                try unpackInt8(values, into: values16, count: count, padded: padded, offset: offset)
                try ctx.runGroups(attention,
                    buffers: [(query16, 0), (keys16, 1), (values16, 2), (gate, 3), (output, 4), (state, 10)],
                    constants: [(UInt32(tokens), 5), (UInt32(start), 6), (UInt32(heads), 7),
                                (UInt32(kvHeads), 8), (0, 9), (UInt32(origin), 11), (UInt32(band), 12)],
                    groups: paddedQueries * ((heads + 3) / 4), threadsPerGroup: 128)
            }
            return
        }
        let keys16: MTLBuffer
        let values16: MTLBuffer
        if precision == .float16 {
            keys16 = keys
            values16 = values
        } else {
            keys16 = try scratch(paddedKV * kvWidth / 2)
            values16 = try scratch(paddedKV * kvWidth / 2)
            if precision == .int8 {
                try unpackInt8(keys, into: keys16, count: kvRows * kvWidth, padded: paddedKV * kvWidth)
                try unpackInt8(values, into: values16, count: kvRows * kvWidth, padded: paddedKV * kvWidth)
            } else if window > 0 {
                let pack = try ctx.pipeline("pack_prefill_kv_f16", in: "lfm3_ops")
                try ctx.run(pack, buffers: [(keys, 0), (values, 1), (keys16, 2), (values16, 3)],
                            constants: [(UInt32(first), 4), (UInt32(kvRows), 5), (UInt32(kvWidth), 6), (mask, 7)],
                            threads: paddedKV * kvWidth)
            } else {
                try storeHalf(keys, in: keys16, first: 0, count: kvRows * kvWidth, padded: paddedKV * kvWidth)
                try storeHalf(values, in: values16, first: 0, count: kvRows * kvWidth, padded: paddedKV * kvWidth)
            }
        }
        let attention = try ctx.pipeline("attention_prefill", in: "lfm3_prefill", metal4: true)
        try ctx.runGroups(attention, buffers: [(query16, 0), (keys16, 1), (values16, 2), (gate, 3), (output, 4)],
                          constants: [(UInt32(tokens), 5), (UInt32(start - first), 6),
                                      (UInt32(heads), 7), (UInt32(kvHeads), 8), (UInt32(window), 9)],
                          groups: paddedQueries * ((heads + 3) / 4), threadsPerGroup: 128)
    }

    private func storeHalf(
        _ source: MTLBuffer, in destination: MTLBuffer, first: Int, count: Int, padded: Int
    ) throws {
        let cast = try ctx.pipeline("cache_rows_f16", in: "lfm3_ops")
        try ctx.run(cast, buffers: [(source, 0, 0), (destination, first * MemoryLayout<Float16>.stride, 1)],
                    constants: [(UInt32(count), 2)], threads: padded)
    }

    private func storeInt8(_ source: MTLBuffer, in destination: MTLBuffer, first: Int, count: Int) throws {
        let pack = try ctx.pipeline("cache_pack_q8", in: "lfm3_gqa")
        try ctx.runGroups(pack, buffers: [(source, 0), (destination, 1)],
                          constants: [(UInt32(first), 2)], groups: count, threadsPerGroup: 32)
    }

    private func unpackInt8(_ source: MTLBuffer, into destination: MTLBuffer, count: Int, padded: Int, offset: Int = 0) throws {
        let unpack = try ctx.pipeline("cache_unpack_q8", in: "lfm3_gqa")
        try ctx.run(unpack, buffers: [(source, offset, 0), (destination, 0, 1)],
                    constants: [(UInt32(count / 4), 2)], threads: padded / 4)
    }

    // MARK: - Ops

    private enum PrefillTile {
        case standard, compact, wide, deep, deep32

        var rows: Int { self == .wide || self == .deep ? 64 : 32 }
        var columns: Int { self == .compact ? 16 : 32 }
        var blockK: Int {
            switch self {
            case .compact: return 128
            case .deep, .deep32: return 256
            case .standard, .wide: return 64
            }
        }
    }

    private struct PrefillPipeline: Hashable {
        let tile: PrefillTile
        let swiglu: Bool
    }

    private var prefillPipelines: [PrefillPipeline: MTLComputePipelineState] = [:]

    /// Fused NVFP4 projection with cooperative FP32 accumulation.
    private static let mppPrefillSource = """
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;
    // Move the sign/exponent/mantissa directly into binary16, then
    // compensate for both exponent biases once per 16-value block.
    inline float e4m3_to_float(uchar s) {
        ushort bits = ushort((uint(s & 127) << 7) | (uint(s & 128) << 8));
        return float(as_type<half>(bits)) * 256.0f;
    }
    inline void expand8(uint word, float sc, threadgroup bfloat4 *dst) {
        uint4 shifted = uint4(word) << uint4(12, 8, 4, 0);
        uint4 packed = ((shifted >> 3) & 0x0e000e00u) | (shifted & 0x80008000u);
        half2 a = as_type<half2>(packed.x), b = as_type<half2>(packed.y);
        half2 c = as_type<half2>(packed.z), d = as_type<half2>(packed.w);
        dst[0] = bfloat4(float4(a.x, b.x, c.x, d.x) * sc);
        dst[1] = bfloat4(float4(a.y, b.y, c.y, d.y) * sc);
    }
    // The final barrier also protects reuse of wTile by a second projection.
    inline auto project_tile(device const uint *w, device const uchar *scales, float g,
                             device bfloat *A, threadgroup bfloat (*wTile)[BLOCK_K],
                             int K, uint tm, uint tn, uint tid, uint tgsize, bool active) {
        constexpr int s = TILE_COLUMNS, M = QUERY_ROWS, bk = BLOCK_K;
        auto a0 = tensor(A + tm * M * K, dextents<int, 2>{bk, M}, array<int, 2>{1, K});
        auto b = tensor(&wTile[0][0], dextents<int, 2>{bk, s}, array<int, 2>{1, bk});
        constexpr auto desc = matmul2d_descriptor(M, s, bk, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
        for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += bk) {
            constexpr uint blocksPerRow = bk / 16;
            for (uint block = tid; block < s * blocksPerRow; block += tgsize) {
                uint r = block / blocksPerRow;
                uint offset = (block % blocksPerRow) * 16;
                uint row = tn * s + r;
                uint kk = uint(k0) + offset;
                float sc = e4m3_to_float(scales[row * (K / 16) + kk / 16]) * g;
                uint2 words = ((device const uint2 *)w)[row * (K / 16) + kk / 16];
                threadgroup bfloat4 *dst = (threadgroup bfloat4 *)&wTile[r][offset];
                expand8(words.x, sc * 0x1p14f, dst);
                expand8(words.y, sc * 0x1p14f, dst + 2);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto a = tensor(A + tm * M * K + k0, dextents<int, 2>{bk, M}, array<int, 2>{1, K});
            if (active) op.run(a, b, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return acc;
    }

    kernel void proj_nvfp4(device const uint *w [[buffer(0)]],
                           device const uchar *scales [[buffer(1)]],
                           device const float *gscale [[buffer(2)]],
                           device bfloat *A [[buffer(3)]],
    #ifdef FUSE_SWIGLU
                           device ushort *C [[buffer(4)]],
                           device const uint *w3 [[buffer(10)]],
                           device const uchar *scales3 [[buffer(11)]],
                           device const float *gscale3 [[buffer(12)]],
    #else
                           device float *C [[buffer(4)]],
    #endif
                           constant uint &Kc [[buffer(5)]],
                           constant uint &Nc [[buffer(6)]],
                           constant uint &groupsM [[buffer(7)]],
                           constant uint &yOffset [[buffer(8)]],
                           constant uint &rowTiles [[buffer(9)]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgsize [[threads_per_threadgroup]]) {
        constexpr int s = TILE_COLUMNS, M = QUERY_ROWS;
        constexpr int bk = BLOCK_K;
        const int K = int(Kc), N = int(Nc);
        // SIMD groups in the threadgroup take distinct query rows and
        // cooperatively unpack one shared block of weights per K step.
        const uint tile = (tgid % groupsM) * (tgsize / 32) + tid / 32;
        const uint tn = tgid / groupsM;
        // Only deep 32-row tiles can end in a partial threadgroup. Idle
        // SIMD groups still unpack weights and reach both barriers. Keep
        // their tensor views in bounds and never store a duplicate tile.
        constexpr bool partial = M == 32 && bk == 256;
        const bool active = !partial || tile < rowTiles;
        const uint tm = active ? tile : 0;
        threadgroup bfloat wTile[s][bk];
        auto acc = project_tile(w, scales, gscale[0], A, wTile, K, tm, tn, tid, tgsize, active);
    #ifdef FUSE_SWIGLU
        auto up = project_tile(w3, scales3, gscale3[0], A, wTile, K, tm, tn, tid, tgsize, active);
        if (active) {
            auto u = up.begin();
            for (auto it = acc.begin(); it != acc.end(); ++it, ++u) {
                const auto xy = acc.get_multidimensional_index(it);
                uint idx = (tm * M + xy[1]) * N + tn * s + xy[0];
                float v = *it;
                uint bits = as_type<uint>(v / (1.0f + exp(-v)) * *u);
                C[idx] = ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            }
        }
    #else
        auto c = tensor(C + yOffset + tm * M * N + tn * s, dextents<int, 2>{s, M}, array<int, 2>{1, N});
        if (active) acc.store(c);
    #endif
    }
    """

    private func mppPrefillPSO(_ tile: PrefillTile, swiglu: Bool) throws -> MTLComputePipelineState {
        let key = PrefillPipeline(tile: tile, swiglu: swiglu)
        if let existing = prefillPipelines[key] { return existing }
        let options = MTLCompileOptions()
        if #available(macOS 26.0, *) {
            options.languageVersion = .version4_0
        } else {
            throw MetalEngineError.commandBufferFailed
        }
        // Match the standalone swiglu_bf16 division, exponential and RNE cast.
        if swiglu { options.mathMode = .safe }
        let source = (swiglu ? "#define FUSE_SWIGLU\n" : "")
            + "#define QUERY_ROWS \(tile.rows)\n#define BLOCK_K \(tile.blockK)\n"
            + "#define TILE_COLUMNS \(tile.columns)\n" + Self.mppPrefillSource
        let library = try ctx.device.makeLibrary(source: source, options: options)
        guard let fn = library.makeFunction(name: "proj_nvfp4") else {
            throw MetalEngineError.functionNotFound("proj_nvfp4")
        }
        let pso = try ctx.device.makeComputePipelineState(function: fn)
        prefillPipelines[key] = pso
        return pso
    }

    /// TensorOps NVFP4 projection over `tokens` rows. Returns a buffer of
    /// ceil(tokens/32)*32 rows; the first `tokens` rows are valid.
    private func prefillActivation(_ x: MTLBuffer, cols: Int, tokens: Int) throws -> MTLBuffer {
        let mp = (tokens + 31) / 32 * 32
        let packed = try scratch(mp * cols / 2)
        try run("f32_to_bf16", buffers: [(x, 0), (packed, 1)],
                constants: [(UInt32(tokens * cols), 2)], threads: mp * cols)
        return packed
    }

    private func projectMPP(_ linear: NVFP4Linear, x: MTLBuffer, tokens: Int) throws -> MTLBuffer {
        let packed = try prefillActivation(x, cols: linear.cols, tokens: tokens)
        return try projectMPP(linear, packed: packed, tokens: tokens)
    }

    /// With an up projection, return packed BF16 SwiGLU rows directly for w2.
    private func projectMPP(_ linear: NVFP4Linear, packed: MTLBuffer, tokens: Int,
                            swigluUp: NVFP4Linear? = nil, into output: MTLBuffer? = nil) throws -> MTLBuffer {
        precondition(linear.rows % 32 == 0 && linear.cols % 64 == 0)
        let mp = (tokens + 31) / 32 * 32
        let apple10 = ctx.device.supportsFamily(.apple10)
        let wide = apple10 && mp.isMultiple(of: 64)
        let tile: PrefillTile
        let simdGroups: Int
        if apple10 && mp <= 64 && linear.cols.isMultiple(of: 128) {
            // More output tiles keep narrow prompts from underfilling the GPU.
            tile = .compact
            simdGroups = mp / 32
        } else if wide && mp.isMultiple(of: 256) {
            // Full chunks and larger unchunked media requests share this path.
            tile = linear.cols.isMultiple(of: 256) ? .deep : .wide
            simdGroups = 4
        } else if apple10 && linear.cols.isMultiple(of: 256) && (96...480).contains(mp) && mp != 128 {
            tile = wide ? .deep : .deep32
            // Share unpacked weights across SIMD groups. At 11, 13 or 15
            // row tiles, allow a short final group instead of padding the input.
            switch mp / tile.rows {
            case 3, 6, 9: simdGroups = 3
            case 5: simdGroups = 5
            case 7, 13: simdGroups = 7
            default: simdGroups = 4
            }
        } else {
            tile = wide ? .wide : .standard
            if wide && mp.isMultiple(of: 128) {
                simdGroups = 2
            } else {
                simdGroups = apple10 && mp.isMultiple(of: 3 * tile.rows) ? 3 : 1
            }
        }
        let rowTiles = mp / tile.rows
        let groupsM = (rowTiles + simdGroups - 1) / simdGroups
        let pso = try mppPrefillPSO(tile, swiglu: swigluUp != nil)
        let w = linear.mppBuffers
        let y = try output ?? scratch(mp * linear.rows / (swigluUp == nil ? 1 : 2))
        var buffers: [(MTLBuffer, Int, Int)] = [
            (w.packed, 0, 0), (w.scales, 0, 1), (w.global, 0, 2), (packed, 0, 3), (y, 0, 4)
        ]
        if let up = swigluUp {
            precondition(up.rows == linear.rows && up.cols == linear.cols)
            let u = up.mppBuffers
            buffers += [(u.packed, 0, 10), (u.scales, 0, 11), (u.global, 0, 12)]
        }
        try ctx.runGroups(
            pso, buffers: buffers,
            constants: [
                (UInt32(linear.cols), 5), (UInt32(linear.rows), 6),
                (UInt32(groupsM), 7), (UInt32(0), 8), (UInt32(rowTiles), 9),
            ],
            groups: groupsM * (linear.rows / tile.columns),
            threadsPerGroup: simdGroups * 32
        )
        return y
    }

    private func fusedResidualNorm(_ x: MTLBuffer, _ post: MTLBuffer, _ hidden: MTLBuffer,
                                   _ norm: MTLBuffer, _ out: MTLBuffer) throws {
        try run("rms_residual_norm", buffers: [(x, 0), (post, 1), (hidden, 2), (norm, 3), (out, 4)],
                floats: [(config.normEps, 5)], groups: 1, threadsPerGroup: 128)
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
        _ function: String, library: String = "lfm3_ops",
        buffers: [(MTLBuffer, Int)],
        slices: [(MTLBuffer, Int, Int)] = [],
        constants: [(UInt32, Int)] = [],
        floats: [(Float, Int)] = [],
        threads: Int? = nil,
        groups: Int? = nil,
        threadsPerGroup: Int = 128
    ) throws {
        let pso = try ctx.pipeline(function, in: library)
        var all = buffers.map { (buffer: $0.0, offset: 0, index: $0.1) }
        if !slices.isEmpty { all.append(contentsOf: slices) }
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

// Keep per-request attention state disjoint. Projection weights, activations
// and the command buffer belong to the model's single serial executor.
extension LFM3GPUModel {
    private func projectBatch(_ w: NVFP4Linear, _ x: MTLBuffer, _ count: Int) throws -> MTLBuffer {
        let y = try scratch(w.rows * count)
        let b = w.mppBuffers
        let full = count == 4 && w.rows.isMultiple(of: 2)
        let threads = w.rows == config.vocabSize ? 256 : 128
        let outputs = threads / 16
        try ctx.runGroups(ctx.pipeline(full ? "gemv_nvfp4_four" : "gemv_nvfp4_batch", in: "nvfp4_gemv"),
            buffers: [(b.packed, 0), (b.scales, 1), (b.global, 2), (x, 3), (y, 4)],
            constants: [(UInt32(w.rows), 5), (UInt32(w.cols), 6), (UInt32(count), 7)],
            groups: (w.rows + outputs - 1) / outputs, threadsPerGroup: threads)
        return y
    }

    private struct BatchProjections {
        let q, k, v, gate, result: MTLBuffer
    }

    private func copyRows(_ source: MTLBuffer, _ row: Int, into out: MTLBuffer,
                           width: Int, destination: Int = 0, count: Int = 1) throws {
        try ctx.run(ctx.pipeline("copy_rows", in: "lfm3_ops"),
                    buffers: [(source, row * width * 4, 0), (out, 0, 1)],
                    constants: [(UInt32(destination), 2), (UInt32(width), 3), (UInt32(count), 4)], threads: width * count)
    }

    // Compact each request's work into a single grid. Each entry records
    // absolute position, tile width, first threadgroup and first partial tile.
    // Entry 4 terminates the ranges. Entry 5 holds the four sliding masks.
    // Allocate once before the layer scratch reset and keep it immutable until
    // both command buffers complete.
    private struct AttentionGrid {
        let layout: MTLBuffer
        let fullWindows: Bool
        let groups: Int
        let tiles: Int
    }

    private func attentionGrid(_ sessions: [LFM3Session]) throws -> AttentionGrid? {
        guard config.hiddenSize == 2048, config.numHeads == 16, config.numKVHeads == 4, config.headDim == 128,
              sessions.allSatisfy({ $0.fullAttentionCache == .int8 }) else { return nil }
        let layout = try scratch(6 * 4)
        let entries = layout.contents().bindMemory(to: SIMD4<UInt32>.self, capacity: 6)
        entries[5] = .zero
        var groups = 0, tiles = 0
        for (row, session) in sessions.enumerated() {
            let n = session.position + 1
            let tile = attentionTile(n, paired: n >= 8192)
            entries[5][row] = session.slidingCacheMask
            entries[row] = SIMD4(UInt32(n - 1), UInt32(tile), UInt32(groups), UInt32(tiles))
            let count = (n + tile - 1) / tile
            tiles += count
            groups += count * (n <= 256 ? 16 : 4)
        }
        for row in sessions.count...4 {
            entries[row] = SIMD4(0, 0, UInt32(groups), UInt32(tiles))
        }
        let sliding = config.slidingWindow == 256 && sessions.allSatisfy { $0.position >= 255 }
        return AttentionGrid(layout: layout, fullWindows: sliding, groups: groups, tiles: tiles)
    }

    private func batchedOperator(_ layer: GPULayer, index: Int, rows: [LFM3Session], grid: AttentionGrid?,
                                 input: MTLBuffer, trail: [Int: MTLBuffer]?) throws -> MTLBuffer {
        let count = rows.count, h = config.hiddenSize
        if let up = layer.inProj, let down = layer.outProj, let kernel = layer.convKernel {
            let p = try projectBatch(up, input, count)
            let g = try scratch(h * count)
            if let trail {
                try ctx.run(ctx.pipeline("conv_verify", in: "lfm3_ops"),
                    buffers: [(p, 0), (rows[0].convHistory[index]!, 1), (kernel, 2), (g, 3), (trail[index]!, 4)],
                    constants: [(UInt32(count), 5), (UInt32(h), 6), (UInt32(config.convLCache), 7)], threads: h)
                return try projectBatch(down, g, count)
            }
            for (i, session) in rows.enumerated() {
                try ctx.run(ctx.pipeline("conv_chunk", in: "lfm3_ops"),
                    buffers: [(p, i * 3 * h * 4, 0), (session.convHistory[index]!, 0, 1),
                              (kernel, 0, 2), (g, i * h * 4, 3)],
                    constants: [(1, 4), (UInt32(h), 5), (UInt32(config.convLCache), 6)], threads: h)
            }
            return try projectBatch(down, g, count)
        }
        guard let q = layer.qProj, let k = layer.kProj, let v = layer.vProj,
              let gate = layer.gateProj, let o = layer.oProj else { throw MetalEngineError.commandBufferFailed }
        let batch = try BatchProjections(q: projectBatch(q, input, count), k: projectBatch(k, input, count),
                                         v: projectBatch(v, input, count), gate: projectBatch(gate, input, count),
                                         result: scratch(count * q.rows))
        // Keep the previous window path while any row has fewer than 256 keys.
        // Full INT8 attention can mix tile sizes and sequence lengths throughout.
        let sliding = layer.type == "sliding_attention"
        if let grid, (!sliding || grid.fullWindows), let qw = layer.qNorm, let kw = layer.kNorm {
            let qr = try scratch(count * 2048)
            // Only INT8 keys need temporary rotated floats.
            let kr = try scratch(sliding ? 1 : count * 512)
            let tiles = sliding ? count * 2 : grid.tiles
            let partial = try scratch(tiles * 16 * 128)
            let stats = try scratch(tiles * 16 * 2)
            let rotated = sliding ? 64 : Int(128 * config.fullPartialRotary) / 2
            let theta = sliding ? config.slidingRopeTheta : config.fullRopeTheta
            let mode: [(UInt32, Int)] = [(sliding ? 1 : 0, 19)]
            // Bind distinct unused buffers for slots outside the live grid.
            var caches: [(MTLBuffer, Int)] = [(grid.layout, 6)]
            for i in 0..<4 {
                caches.append((i < count ? rows[i].kCache[index]! : try scratch(1), 7+i))
                caches.append((i < count ? rows[i].vCache[index]! : try scratch(1), 11+i))
            }
            try ctx.runGroups(ctx.pipeline("prepare_batch_split", in: "lfm3_prepare"),
                buffers: [(batch.q,0), (batch.k,1), (batch.v,2), (qw,3), (kw,4), (qr,5), (kr,15)] + caches,
                constants: mode + [(UInt32(rotated),16), (config.normEps.bitPattern,17), (theta.bitPattern,18)],
                groups: count * 24, threadsPerGroup: 128)
            try ctx.runGroups(ctx.pipeline(sliding ? "attention_batch_window" : "attention_batch_q8", in: "lfm3_prepare"),
                buffers: [(qr,0), (partial,1), (stats,2)] + caches,
                groups: sliding ? count * 32 : grid.groups, threadsPerGroup: 128)
            try ctx.runGroups(ctx.pipeline("reduce_batch_split", in: "lfm3_prepare"),
                buffers: [(partial,0), (stats,1), (batch.gate,2), (batch.result,3), (grid.layout,6)],
                constants: mode, groups: count * 16, threadsPerGroup: 32)
            return try projectBatch(o, batch.result, count)
        }
        // One causal dispatch can attend to every proposed row below
        // the split-attention threshold. Keep serial reduction order above it.
        if trail != nil, rows[0].position + count < 256 {
            let s = rows[0]
            _ = try attentionCached(layer, input, count, startPos: s.position, extended: false,
                                    precision: .float32, cacheMask: .max, k: s.kCache[index]!,
                                    v: s.vCache[index]!, batch: batch)
            return try projectBatch(o, batch.result, count)
        }
        if trail == nil, (2...4).contains(count), config.headDim == 128, let qw = layer.qNorm, let kw = layer.kNorm,
           rows.allSatisfy({ $0.position < 255 &&
               (sliding ? $0.position < config.slidingWindow && UInt32($0.position) <= $0.slidingCacheMask
                        : $0.fullAttentionCache == .float32) }) {
            let heads = config.numHeads, kv = config.numKVHeads
            let rotated = sliding ? 64 : Int(128 * config.fullPartialRotary) / 2
            let theta = sliding ? config.slidingRopeTheta : config.fullRopeTheta
            let qr = try scratch(count * heads * 128)
            var caches: [(MTLBuffer, Int)] = []
            var positions: [(UInt32, Int)] = [(UInt32(heads), 14), (UInt32(kv), 15)]
            for (i, session) in rows.enumerated() {
                caches.append((session.kCache[index]!, 6+i))
                caches.append((session.vCache[index]!, 10+i))
                positions.append((UInt32(session.position), 19+i))
            }
            // Both kernels expose four cache slots, but the dispatch below
            // launches only live rows. Bind distinct unused buffers so these
            // slots never alias a live request's writable cache.
            for i in count..<4 {
                caches.append((try scratch(1), 6+i))
                caches.append((try scratch(1), 10+i))
                positions.append((0, 19+i))
            }
            try ctx.runGroups(ctx.pipeline("prepare_four", in: "lfm3_ops"),
                buffers: [(batch.q,0), (batch.k,1), (batch.v,2), (qw,3), (kw,4), (qr,5)] + caches,
                constants: positions + [(UInt32(rotated),16), (config.normEps.bitPattern,17), (theta.bitPattern,18)],
                groups: count * (heads + kv), threadsPerGroup: 128)
            try ctx.runGroups(ctx.pipeline("attend_four", in: "lfm3_ops"),
                buffers: [(qr,0), (batch.gate,1), (batch.result,2)] + caches,
                constants: positions + [((1 / sqrtf(128)).bitPattern,16)],
                groups: count * heads, threadsPerGroup: 128)
            return try projectBatch(o, batch.result, count)
        }
        let next = poolIndex
        for (i, session) in rows.enumerated() {
            poolIndex = next
            let sliding = layer.type == "sliding_attention"
            _ = try attentionCached(layer, input, 1, startPos: session.position + (trail == nil ? 0 : i),
                                    extended: session.maxContext > 4096,
                                    precision: sliding ? .float32 : session.fullAttentionCache,
                                    cacheMask: sliding ? session.slidingCacheMask : .max,
                                    k: session.kCache[index]!, v: session.vCache[index]!,
                                    batch: batch, row: i)
        }
        poolIndex = next
        return try projectBatch(o, batch.result, count)
    }

    private func batchSelections(_ norm: MTLBuffer, count n: Int, suppressing: [UInt32]) throws -> [MTLBuffer] {
        let h = config.hiddenSize
        let logits: MTLBuffer
        if let fastHead {
            logits = try projectBatch(fastHead, norm, n)
        } else {
            logits = try scratch(n * config.vocabSize)
            try ctx.runGroups(ctx.pipeline("lm_head_bf16_batch", in: "lfm3_ops"),
                              buffers: [(embedding, embeddingOffset, 0), (norm, 0, 1), (logits, 0, 2)],
                              constants: [(UInt32(h), 3), (UInt32(n), 4), (UInt32(config.vocabSize), 5)],
                              groups: config.vocabSize, threadsPerGroup: 128)
        }
        var selections: [MTLBuffer] = []
        for i in 0..<n {
            selections.append(try encodeArgmax(logits, suppressing: suppressing, row: i))
        }
        return selections
    }

    /// Fresh short prompts share the FFN and vocabulary projection. Single-token
    /// prompts stay on GEMV, and long ones retain the chunked prefill path.
    func startPrompts(_ prompts: [[Int]], sessions: [LFM3Session], suppressing: [UInt32]) throws -> [Int] {
        let n = sessions.count, h = config.hiddenSize
        precondition(n == prompts.count && (1...4).contains(n))
        guard n > 1, ctx.device.supportsFamily(.apple10) else {
            return try zip(prompts, sessions).map {
                Int(try forward(tokenIDs: $0, session: $1, argmaxOnly: true, suppressing: suppressing)[0])
            }
        }
        let spans = Array(zip(sessions, prompts.map(\.count)))
        let ids = prompts.flatMap { $0 }
        defer { ctx.discardBatch() }
        poolIndex = 0
        perOp = false
        let x = try scratch(h * ids.count)
        let input = try scratch(ids.count)
        let p = input.contents().assumingMemoryBound(to: UInt32.self)
        for i in ids.indices { p[i] = UInt32(ids[i]) }
        try ctx.beginBatch()
        try ctx.run(ctx.pipeline("embed_lookup", in: "lfm3_ops"),
                    buffers: [(embedding, embeddingOffset, 0), (input, 0, 1), (x, 0, 2)],
                    constants: [(UInt32(h), 3)], threads: h * ids.count)
        for (i, layer) in layers.enumerated() {
            poolIndex = 1
            try apply(layer, index: i, hidden: x, tokens: ids.count, dump: nil, prompts: spans)
        }
        poolIndex = 1
        let last = try scratch(h * n)
        var end = 0
        for i in prompts.indices {
            end += prompts[i].count
            try copyRows(x, end - 1, into: last, width: h, destination: i)
        }
        let norm = try scratch(h * n)
        try rmsRows(x: last, w: embeddingNormBuffer, out: norm, rows: n, n: h)
        let selections = try batchSelections(norm, count: n, suppressing: suppressing)
        lastGPUSeconds = try ctx.endBatch()
        for (session, length) in spans { session.position += length }
        return selections.map { Int(read($0, count: 2)[1]) }
    }

    /// Verify a known input followed by up to three guesses in one causal
    /// sequence. Commit only inputs whose preceding predictions agreed.
    func verify(_ inputs: [Int], session: LFM3Session, suppressing: [UInt32],
                trail: inout [Int: MTLBuffer]) throws -> ArraySlice<Int> {
        precondition((2...4).contains(inputs.count) && session.engine === self)
        precondition(session.position + inputs.count <= session.maxContext)
        precondition(session.fullAttentionCache == .float32 && session.slidingCacheMask == .max)
        precondition(ctx.device.supportsFamily(.apple10))
        let stride = config.hiddenSize * MemoryLayout<Float>.stride
        for (i, history) in session.convHistory.enumerated() where trail[i] == nil {
            guard let history else { continue }
            guard let buffer = ctx.device.makeBuffer(length: history.length + 4 * stride, options: .storageModeShared)
            else { throw MetalEngineError.commandBufferFailed }
            trail[i] = buffer
        }
        let rows = Array(repeating: session, count: inputs.count)
        let verified = try decodeRows(inputs, sessions: rows, suppressing: suppressing, trail: trail)
        var consumed = 1
        while consumed < inputs.count, inputs[consumed] == verified[consumed - 1] { consumed += 1 }
        // Future KV entries are invisible until overwritten. Convolution state
        // must be restored at the exact accepted boundary, even on a miss.
        session.position += consumed
        for (i, buffer) in trail {
            let history = session.convHistory[i]!
            memcpy(history.contents(), buffer.contents().advanced(by: consumed * stride), history.length)
        }
        return verified.prefix(consumed)
    }

    /// The scheduler supplies one independent session per row.
    func decodeStep(_ ids: [Int], sessions: [LFM3Session], suppressing: [UInt32]) throws -> [Int] {
        try decodeRows(ids, sessions: sessions, suppressing: suppressing, trail: nil)
    }

    private func decodeRows(_ ids: [Int], sessions: [LFM3Session], suppressing: [UInt32],
                            trail: [Int: MTLBuffer]?) throws -> [Int] {
        let n = sessions.count, h = config.hiddenSize
        precondition(n == ids.count && (1...4).contains(n))
        if n == 1 || !ctx.device.supportsFamily(.apple10) {
            return try zip(ids, sessions).map {
                Int(try forward(tokenIDs: [$0], session: $1, argmaxOnly: true, suppressing: suppressing)[0])
            }
        }
        defer { ctx.discardBatch() }
        poolIndex = 0
        perOp = false
        let x = try scratch(h * n)
        let idBuffer = try scratch(n)
        for i in ids.indices { idBuffer.contents().storeBytes(of: UInt32(ids[i]), toByteOffset: i * 4, as: UInt32.self) }
        try ctx.beginBatch()
        try ctx.run(ctx.pipeline("embed_lookup", in: "lfm3_ops"),
                    buffers: [(embedding, embeddingOffset, 0), (idBuffer, 0, 1), (x, 0, 2)],
                    constants: [(UInt32(h), 3)], threads: h * n)
        let norm = try scratch(n * h)
        let grid = try attentionGrid(sessions)
        let first = poolIndex
        var prefix: MTLCommandBuffer?
        defer { prefix?.waitUntilCompleted() }
        for (i, layer) in layers.enumerated() {
            // Launch the first three layers while the CPU encodes the rest.
            // Tracked resources on one queue keep scratch reuse ordered.
            if i == 3 {
                prefix = try ctx.submitPrefix()
                try ctx.beginBatch()
            }
            poolIndex = first
            try rmsRows(x: x, w: layer.operatorNorm, out: norm, rows: n, n: h)
            let op = try batchedOperator(layer, index: i, rows: sessions, grid: grid, input: norm, trail: trail)
            if let post = layer.postOperatorNorm {
                try rmsRowsAdd(x: op, w: post, into: x, rows: n, n: h)
            } else { try addInPlace(x, op, count: h * n) }
            poolIndex = first
            try rmsRows(x: x, w: layer.ffnNorm, out: norm, rows: n, n: h)
            let ffn = config.intermediateSize
            let act = try scratch(n * ffn)
            let up = layer.w1.mppBuffers
            let gate = layer.w3.mppBuffers
            let kernel = n == 4 ? "gemv_nvfp4_four_gate" : "gemv_nvfp4_batch_gate"
            try ctx.runGroups(ctx.pipeline(kernel, in: "nvfp4_gemv"),
                buffers: [(up.packed, 0), (up.scales, 1), (up.global, 2), (norm, 3), (act, 4),
                          (gate.packed, 8), (gate.scales, 9), (gate.global, 10)],
                constants: [(UInt32(ffn), 5), (UInt32(h), 6), (UInt32(n), 7)],
                groups: (ffn + 3) / 4, threadsPerGroup: 128)
            let f = try projectBatch(layer.w2, act, n)
            if let post = layer.postFFNNorm {
                try rmsRowsAdd(x: f, w: post, into: x, rows: n, n: h)
            } else { try addInPlace(x, f, count: h * n) }
        }
        poolIndex = first
        try rmsRows(x: x, w: embeddingNormBuffer, out: norm, rows: n, n: h)
        let selections = try batchSelections(norm, count: n, suppressing: suppressing)
        lastGPUSeconds = try ctx.endBatch()
        if let submitted = prefix {
            submitted.waitUntilCompleted()
            prefix = nil
            if let error = submitted.error { throw error }
            lastGPUSeconds += max(0, submitted.gpuEndTime - submitted.gpuStartTime)
        }
        if trail == nil { for session in sessions { session.position += 1 } }
        return selections.map { Int(read($0, count: 2)[1]) }
    }
}

extension LFM3GPUModel {
    /// Single-stream greedy decode starting with an already selected input ID.
    /// Each emitted ID (including a stop) is a prediction. Only consumed inputs
    /// advance the session. Like forward(), use one serial caller per context.
    /// Do not reenter the model from the callback. Discard the session on GPU failure.
    public func decodePrepared(
        from id: Int, session: LFM3Session, limit: Int,
        suppressing: [UInt32], stop: Set<Int>, onToken: (Int) throws -> Void
    ) throws {
        precondition(session.engine === self && (0..<config.vocabSize).contains(id))
        guard limit >= 0, limit <= session.maxContext - session.position else {
            throw MetalEngineError.contextLimitExceeded(session.maxContext)
        }
        lastGPUSeconds = 0
        guard limit > 0 else { return }
        guard let input = ctx.buffer([UInt32(id)]) else { throw MetalEngineError.commandBufferFailed }
        perOp = false
        defer { ctx.discardBatch() }
        var selection = try prepareToken(input, session, suppressing)
        for step in 0..<limit {
            let command = try ctx.submitPrefix()
            session.position += 1
            // Encode references only. No CPU writes to shared scratch and no
            // second submission until the preceding GPU work has completed.
            let pending = Result {
                step + 1 < limit ? try prepareToken(input, session, suppressing) : nil
            }
            command.waitUntilCompleted()
            if let error = command.error {
                session.position -= 1
                throw error
            }
            lastGPUSeconds += max(0, command.gpuEndTime - command.gpuStartTime)
            let id = Int(selection.contents().load(fromByteOffset: 4, as: Float.self))
            guard id >= 0 else { return }
            try onToken(id)
            guard !stop.contains(id), let next = try pending.get() else { return }
            input.contents().storeBytes(of: UInt32(id), as: UInt32.self)
            selection = next
        }
    }

    private func prepareToken(
        _ input: MTLBuffer, _ session: LFM3Session, _ suppressed: [UInt32]
    ) throws -> MTLBuffer {
        let h = config.hiddenSize
        poolIndex = 0
        let hidden = try scratch(h)
        try ctx.beginBatch()
        try ctx.run(ctx.pipeline("embed_lookup", in: "lfm3_ops"),
                    buffers: [(embedding, embeddingOffset, 0), (input, 0, 1), (hidden, 0, 2)],
                    constants: [(UInt32(h), 3)], threads: h)
        // Reserve the second scratch slot across layers. Each FFN writes the
        // next normalized input here, ending with the vocabulary projection.
        let norm = try scratch(h)
        let fuse = h == 2048 && ctx.device.supportsFamily(.apple10) && !layers.isEmpty
            && layers.allSatisfy { $0.postFFNNorm != nil }
        if fuse {
            try rmsRows(x: hidden, w: layers[0].operatorNorm, out: norm, rows: 1, n: h)
        }
        for (i, layer) in layers.enumerated() {
            poolIndex = fuse ? 2 : 1
            try apply(layer, index: i, hidden: hidden, tokens: 1, dump: nil, session: session, prepared: true,
                      preparedNorm: fuse ? norm : nil)
        }
        poolIndex = 2
        if !fuse {
            try rmsRows(x: hidden, w: embeddingNormBuffer, out: norm, rows: 1, n: h)
        }
        let logits = try scratch(config.vocabSize)
        if let fastHead {
            try fastHead.run(ctx, x: norm, y: logits)
        } else {
            try runBF16Head(norm, into: logits)
        }
        return try encodeArgmax(logits, suppressing: suppressed)
    }
}

extension LFM3GPUModel {
    // Owned by one queue entry. Session position advances only after the
    // last layer, so all three passes see the same token and RoPE offsets.
    final class AdmissionProgress {
        fileprivate var paused: (layer: Int, hidden: MTLBuffer)?
        var isPaused: Bool { paused != nil }
    }

    /// The scheduler has validated the entire request and owns this session.
    /// Intermediate slices only append KV and convolution history. Discard the
    /// session on failure, just as for a failed continuous decode step.
    func admitSlice(_ ids: [Int], media: MediaFeatures?, session: LFM3Session,
                    budget: Int, suppressing: [UInt32], progress: AdmissionProgress? = nil) throws -> Int? {
        let start = session.length
        let end = min(ids.count, start + budget)
        let final = end == ids.count
        let range = start..<end
        let features = progress?.paused != nil ? nil :
            (range == ids.indices ? media : media?.slice(range, width: config.hiddenSize))
        let result = try forwardChunk(tokenIDs: Array(ids[range]), dump: nil, session: session,
                                      argmaxOnly: true, media: features, suppressing: suppressing,
                                      finalLogits: final, remainingRows: ids.count - end, admission: progress)
        return final && progress?.paused == nil ? Int(result[0]) : nil
    }
}

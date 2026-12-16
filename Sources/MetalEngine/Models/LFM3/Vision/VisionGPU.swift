import Foundation
import Metal

/// GPU vision tower + projector for LFM3.
///
/// Same math as `LFM3VisionModel` (validated against the MLX reference),
/// but with the fusions: the conv block's reshape/transpose permutation is
/// folded into the depthwise kernel, weights are read as BF16 with 16-byte
/// loads, the FFN up-projections run on Metal 4 TensorOps, and the whole
/// tower runs in one command buffer.
public final class LFM3VisionGPUModel {
    public typealias Config = LFM3VisionModel.Config
    static let prefix = LFM3VisionModel.prefix

    let ctx: MetalContext
    let store: OllamaModel
    public let config: Config
    public private(set) var lastGPUSeconds: Double = 0
    private typealias Weight = (buffer: MTLBuffer, offset: Int)
    private var weightCache: [String: Weight] = [:]
    private var vectorCache: [String: MTLBuffer] = [:]
    private var mppLibrary: MTLLibrary?
    private var mppPipelines: [String: MTLComputePipelineState] = [:]
    private let useSIMDAttention: Bool
    private lazy var fusedFFN: MTLComputePipelineState? = {
        guard ctx.device.supportsFamily(.apple10), config.hidden == 1024, config.intermediate == 2560,
              let kernel = try? ctx.pipeline("vision_fused_swiglu", in: "audio_tensorops", metal4: true),
              kernel.threadExecutionWidth == 32, kernel.maxTotalThreadsPerThreadgroup >= 512 else { return nil }
        return kernel
    }()
    private var scratchPool: [MTLBuffer] = []
    private var scratchIndex = 0

    public init(
        store: OllamaModel, ctx: MetalContext, config: Config = Config(),
        useSIMDAttention: Bool = true
    ) {
        self.store = store
        self.ctx = ctx
        self.config = config
        self.useSIMDAttention = useSIMDAttention && ctx.device.supportsFamily(.apple10)
    }

    /// MPP TensorOps GEMM: C[M,N] = A[M,K] * B[K,N] with B in [N,K] layout.
    /// Tensor axes are {X/columns, Y/rows} with stride 1 on X; the descriptor
    /// carries the RHS transpose.
    private static let mppSource = """
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;
    kernel void proj(device bfloat *A [[buffer(0)]],
                     device bfloat *B [[buffer(1)]],
                     device float *C [[buffer(2)]],
                     constant uint &Kc [[buffer(3)]],
                     constant uint &Nc [[buffer(4)]],
                     constant uint &tilesM [[buffer(5)]],
                     uint tgid [[threadgroup_position_in_grid]]) {
        constexpr int m = 32, n = 64;
        const int K = int(Kc), N = int(Nc);
        // Revisit a band of activation rows across output columns before
        // advancing through a large image. Only the final band can be short.
        constexpr uint bandRows = 32;
        const uint bandSize = bandRows * (Nc / n);
        const uint first = (tgid / bandSize) * bandRows;
        const uint height = min(bandRows, tilesM - first);
        const uint localTile = tgid % bandSize;
        const uint tm = first + localTile % height, tn = localTile / height;
        auto a = tensor(A + tm * m * K, dextents<int, 2>{K, m}, array<int, 2>{1, K});
        auto b = tensor(B + tn * n * K, dextents<int, 2>{K, n}, array<int, 2>{1, K});
        auto c = tensor(C + tm * m * N + tn * n, dextents<int, 2>{n, m}, array<int, 2>{1, N});
        constexpr auto desc = matmul2d_descriptor(m, n, dynamic_length_v<int>, false, true);
        matmul2d<desc, execution_simdgroup> op;
        op.run(a, b, c);
    }

    kernel void vision_to_half(device const float *src [[buffer(0)]],
                               device half *out [[buffer(1)]],
                               uint i [[thread_position_in_grid]]) {
        out[i] = half(src[i]);
    }

    kernel void vision_scores(device half *q [[buffer(0)]], device half *k [[buffer(1)]],
                              device half *scores [[buffer(2)]], constant uint &n [[buffer(3)]],
                              constant uint &heads [[buffer(4)]], constant uint &kvHeads [[buffer(5)]],
                              uint gid [[threadgroup_position_in_grid]]) {
        constexpr int tile = 32, d = 64;
        const int tiles = int(n) / tile;
        const int qRow = int(gid) % tiles * tile, kRow = int(gid) / tiles % tiles * tile;
        const int head = int(gid) / (tiles * tiles), kv = head / int(heads / kvHeads);
        auto a = tensor(q + (qRow * heads + head) * d, dextents<int, 2>{d, tile},
                        array<int, 2>{1, int(heads) * d});
        auto b = tensor(k + (kRow * kvHeads + kv) * d, dextents<int, 2>{d, tile},
                        array<int, 2>{1, int(kvHeads) * d});
        auto c = tensor(scores + (head * n + qRow) * n + kRow, dextents<int, 2>{tile, tile},
                        array<int, 2>{1, int(n)});
        constexpr auto desc = matmul2d_descriptor(tile, tile, d, false, true);
        matmul2d<desc, execution_simdgroup> op;
        op.run(a, b, c);
    }

    kernel void vision_probabilities(device half *scores [[buffer(0)]], constant uint &n [[buffer(1)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]]) {
        device half *values = scores + row * n;
        threadgroup float partial[4];
        float maximum = -INFINITY;
        for (uint i = tid; i < n; i += 128) maximum = max(maximum, float(values[i]));
        maximum = simd_max(maximum);
        if (tid % 32 == 0) partial[tid / 32] = maximum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maximum = max(max(partial[0], partial[1]), max(partial[2], partial[3]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint i = tid; i < n; i += 128) total += exp((float(values[i]) - maximum) * 0.125f);
        total = simd_sum(total);
        if (tid % 32 == 0) partial[tid / 32] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = partial[0] + partial[1] + partial[2] + partial[3];
        for (uint i = tid; i < n; i += 128) {
            values[i] = half(exp((float(values[i]) - maximum) * 0.125f) / total);
        }
    }

    kernel void vision_values(device half *p [[buffer(0)]], device half *v [[buffer(1)]],
                              device float *out [[buffer(2)]], constant uint &n [[buffer(3)]],
                              constant uint &heads [[buffer(4)]], constant uint &kvHeads [[buffer(5)]],
                              uint gid [[threadgroup_position_in_grid]]) {
        constexpr int tile = 32, d = 64;
        const int tiles = int(n) / tile;
        const int row = int(gid) % tiles * tile, col = int(gid) / tiles % 2 * tile;
        const int head = int(gid) / (tiles * 2), kv = head / int(heads / kvHeads);
        auto a = tensor(p + (head * n + row) * n, dextents<int, 2>{int(n), tile},
                        array<int, 2>{1, int(n)});
        auto b = tensor(v + kv * d + col, dextents<int, 2>{tile, int(n)},
                        array<int, 2>{1, int(kvHeads) * d});
        auto c = tensor(out + (row * heads + head) * d + col, dextents<int, 2>{tile, tile},
                        array<int, 2>{1, int(heads) * d});
        constexpr auto desc = matmul2d_descriptor(tile, tile, dynamic_length_v<int>);
        matmul2d<desc, execution_simdgroup> op;
        op.run(a, b, c);
    }
    """

    // MARK: - Weights

    /// Keep immutable BF16 matrices file-backed, as in the audio encoder.
    /// A nonaligned tensor or a driver refusing the mapping uses a private copy.
    private func weight(_ name: String) throws -> Weight {
        if let cached = weightCache[name] { return cached }
        let url = try store.url(name)
        let file = try MappedSafetensors(url: url)
        let info = try file.info(name)
        guard info.dtype == "BF16" else { throw SafetensorsError.badHeader }
        let weight: Weight
        if let mapped = ctx.mappedTensor(url: url, offset: file.fileOffset(info),
                                         bytes: info.end - info.start, alignment: 16) {
            weight = mapped
        } else {
            weight = try file.withTensor(name) { _, raw in
                guard let copy = ctx.buffer(bytes: raw) else { throw MetalEngineError.commandBufferFailed }
                return (copy, 0)
            }
        }
        weightCache[name] = weight
        return weight
    }

    private func floatVector(_ name: String) throws -> MTLBuffer {
        if let cached = vectorCache[name] { return cached }
        let file = try MappedSafetensors(url: store.url(name))
        let values: [Float] = try file.withTensor(name) { info, raw in
            let count = info.shape.reduce(1, *)
            return (0..<count).map {
                LFM3Model.bf16ToFloat(raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self))
            }
        }
        guard let b = ctx.buffer(values) else { throw MetalEngineError.commandBufferFailed }
        vectorCache[name] = b
        return b
    }

    // MARK: - Buffers

    private func scratch(_ floats: Int) throws -> MTLBuffer {
        let index = scratchIndex
        scratchIndex += 1
        let bytes = floats * MemoryLayout<Float>.stride
        if index < scratchPool.count, scratchPool[index].length >= bytes {
            return scratchPool[index]
        }
        guard let b = ctx.device.makeBuffer(
            length: bytes,
            options: .storageModeShared
        ) else { throw MetalEngineError.commandBufferFailed }
        if index == scratchPool.count {
            scratchPool.append(b)
        } else {
            scratchPool[index] = b
        }
        return b
    }

    private func buffer(_ values: [Float]) throws -> MTLBuffer {
        guard let b = ctx.buffer(values) else { throw MetalEngineError.commandBufferFailed }
        return b
    }

    private func read(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: p, count: count))
    }

    private func scalar(_ v: Float) throws -> MTLBuffer {
        try buffer([v])
    }

    // MARK: - Ops

    private func runGroups(
        _ function: String, buffers: [(MTLBuffer, Int)],
        constants: [(UInt32, Int)] = [], floats: [(Float, Int)] = [],
        groups: Int, threadsPerGroup: Int = 128, in library: String = "vision_ops"
    ) throws {
        let pso = try ctx.pipeline(function, in: library)
        var all = buffers.map { (buffer: $0.0, offset: 0, index: $0.1) }
        for (value, index) in floats {
            all.append((buffer: try scalar(value), offset: 0, index: index))
        }
        try ctx.runGroups(pso, buffers: all, constants: constants,
                          groups: groups, threadsPerGroup: threadsPerGroup)
    }

    private func run(
        _ function: String, buffers: [(MTLBuffer, Int)],
        constants: [(UInt32, Int)] = [], floats: [(Float, Int)] = [],
        threads: Int, in library: String = "vision_ops"
    ) throws {
        let pso = try ctx.pipeline(function, in: library)
        var all = buffers.map { (buffer: $0.0, offset: 0, index: $0.1) }
        for (value, index) in floats {
            all.append((buffer: try scalar(value), offset: 0, index: index) )
        }
        try ctx.run(pso, buffers: all, constants: constants, threads: threads)
    }

    /// y[t] = W x[t] for all tokens. Uses TensorOps when the output rows tile
    /// to 64; otherwise the scalar tiled GEMV.
    private func linear(
        _ x: MTLBuffer, tokens: Int, cols: Int, rows: Int, _ name: String
    ) throws -> MTLBuffer {
        if rows % 64 == 0 {
            return try linearMPP(x, tokens: tokens, cols: cols, rows: rows, name)
        }
        let w = try weight(name)
        let y = try scratch(tokens * rows)
        if tokens > 1 {
            let pso = try ctx.pipeline("gemv_bf16_mt", in: "vision_ops")
            var start = 0
            while start < tokens {
                let n = min(8, tokens - start)
                try ctx.runGroups(
                    pso,
                    buffers: [(w.buffer, w.offset, 0), (x, 0, 1), (y, 0, 2)],
                    constants: [
                        (UInt32(rows), 3), (UInt32(cols), 4),
                        (UInt32(start), 5), (UInt32(n), 6),
                    ],
                    groups: rows,
                    threadsPerGroup: 128
                )
                start += 8
            }
            return y
        }
        let pso = try ctx.pipeline("gemv_bf16", in: "vision_ops")
        try ctx.runGroups(
            pso,
            buffers: [(w.buffer, w.offset, 0), (x, 0, 1), (y, 0, 2)],
            constants: [(UInt32(rows), 3), (UInt32(cols), 4)],
            groups: rows,
            threadsPerGroup: 128
        )
        return y
    }

    /// TensorOps dense projection: BF16 weights, FP32 output, padded rows.
    private func linearMPP(
        _ x: MTLBuffer, tokens: Int, cols: Int, rows: Int, _ name: String
    ) throws -> MTLBuffer {
        let packed = try bf16Activation(x, tokens: tokens, cols: cols)
        return try project(packed, tokens: tokens, cols: cols, rows: rows, name)
    }

    /// Project an activation already in BF16 with zero padding to 32 rows.
    private func project(
        _ packed: MTLBuffer, tokens: Int, cols: Int, rows: Int, _ name: String
    ) throws -> MTLBuffer {
        let mp = (tokens + 31) / 32 * 32
        guard rows.isMultiple(of: 64) else { throw MetalEngineError.commandBufferFailed }
        let pso = try mppPipeline("proj")
        let w = try weight(name)
        let out = try scratch(mp * rows)
        try ctx.runGroups(
            pso,
            buffers: [(packed, 0, 0), (w.buffer, w.offset, 1), (out, 0, 2)],
            constants: [(UInt32(cols), 3), (UInt32(rows), 4), (UInt32(mp / 32), 5)],
            groups: (mp / 32) * (rows / 64),
            threadsPerGroup: 32
        )
        return out
    }

    private func mppPipeline(_ name: String) throws -> MTLComputePipelineState {
        if let pso = mppPipelines[name] { return pso }
        if mppLibrary == nil {
            guard #available(macOS 26.0, *) else { throw MetalEngineError.commandBufferFailed }
            let options = MTLCompileOptions()
            options.languageVersion = .version4_0
            mppLibrary = try ctx.device.makeLibrary(source: Self.mppSource, options: options)
        }
        guard let fn = mppLibrary?.makeFunction(name: name) else { throw MetalEngineError.functionNotFound(name) }
        let pso = try ctx.device.makeComputePipelineState(function: fn)
        mppPipelines[name] = pso
        return pso
    }

    private func rms(_ x: MTLBuffer, weight name: String, rows: Int, n: Int,
                     into destination: MTLBuffer? = nil) throws -> MTLBuffer {
        let w = try floatVector(name)
        let out = try destination ?? scratch(rows * n)
        try runGroups("rms_norm_rows", buffers: [(x, 0), (w, 1), (out, 2)],
                      constants: [(UInt32(n), 3)], floats: [(config.eps, 4)],
                      groups: rows, threadsPerGroup: 128, in: "lfm3_ops")
        return out
    }

    private func headNorm(_ x: MTLBuffer, weight name: String, rows: Int, heads: Int, d: Int) throws -> MTLBuffer {
        let w = try floatVector(name)
        let out = try scratch(rows * d)
        try runGroups("rms_norm_heads", buffers: [(x, 0), (w, 1), (out, 2)],
                      constants: [(UInt32(heads), 3), (UInt32(d), 4)], floats: [(config.eps, 5)],
                      groups: rows, threadsPerGroup: 128, in: "lfm3_ops")
        return out
    }

    private func addInPlace(_ a: MTLBuffer, _ b: MTLBuffer, count: Int) throws {
        try run("add_inplace", buffers: [(a, 0), (b, 1)], threads: count, in: "lfm3_ops")
    }

    // MARK: - Blocks

    private func operatorInput(_ x: MTLBuffer, tokens: Int, layer: Int) throws -> MTLBuffer {
        let name = "\(Self.prefix)layers.\(layer).operator_norm.weight"
        if fusedFFN != nil {
            let padded = (tokens + 31) / 32 * 32
            let packed = try scratch(padded * config.hidden / 2)
            try runGroups("vision_operator_pack",
                          buffers: [(x, 0), (try floatVector(name), 1), (packed, 2)],
                          constants: [(UInt32(tokens), 3)], floats: [(config.eps, 4)],
                          groups: padded, threadsPerGroup: 128)
            return packed
        }
        let normalized = try rms(x, weight: name, rows: tokens, n: config.hidden)
        return try bf16Activation(normalized, tokens: tokens, cols: config.hidden)
    }

    private func convBlock(_ x: MTLBuffer, layer i: Int, height: Int, width: Int, tokens: Int) throws -> MTLBuffer {
        let d = config.hidden
        let start = scratchIndex
        let p = "\(Self.prefix)layers.\(i).conv"
        let proj: MTLBuffer
        if (3 * d).isMultiple(of: 64) {
            let packed = try operatorInput(x, tokens: tokens, layer: i)
            proj = try project(packed, tokens: tokens, cols: d, rows: 3 * d, p + ".in_proj.weight")
        } else {
            let norm = "\(Self.prefix)layers.\(i).operator_norm.weight"
            let normalized = try rms(x, weight: norm, rows: tokens, n: d)
            proj = try linear(normalized, tokens: tokens, cols: d, rows: 3 * d, p + ".in_proj.weight")
        }
        let kernel = try floatVector(p + ".spatial_conv.weight")
        let merged = try scratch(tokens * d)
        try run("vision_conv",
                buffers: [(proj, 0), (kernel, 1), (merged, 2)],
                constants: [(UInt32(height), 3), (UInt32(width), 4), (UInt32(d), 5)],
                threads: tokens * d)
        scratchIndex = start  // Only merged remains live, past the two projection slots.
        return try linear(merged, tokens: tokens, cols: d, rows: d, p + ".out_proj.weight")
    }

    // Consumes a fresh Q or K projection. Its unrotated values have no later readers.
    private func rotateHead(_ x: MTLBuffer, weight: String, tokens: Int,
                            heads: Int, width: Int, d: Int) throws -> MTLBuffer {
        if d == 64 && ctx.device.supportsFamily(.apple10) {
            try run("vision_norm_rope64", buffers: [(x, 0), (try floatVector(weight), 1)],
                    constants: [(UInt32(heads), 2), (UInt32(width), 3)],
                    floats: [(config.eps, 4), (config.ropeTheta, 5)], threads: tokens * heads * 32)
            return x
        }
        let normalized = try headNorm(x, weight: weight, rows: tokens * heads, heads: heads, d: d)
        let rotated = try scratch(tokens * heads * d)
        try run("rope2d", buffers: [(normalized, 0), (rotated, 1)],
                constants: [(UInt32(heads), 2), (UInt32(width), 3), (UInt32(d), 4)],
                floats: [(config.ropeTheta, 5)], threads: tokens * heads)
        return rotated
    }

    private func attention(
        _ x: MTLBuffer, layer i: Int, height: Int, width: Int, tokens: Int
    ) throws -> MTLBuffer {
        let d = config.hidden / config.heads
        let start = scratchIndex
        let p = "\(Self.prefix)layers.\(i).self_attn"
        let packed = try operatorInput(x, tokens: tokens, layer: i)
        let q = try project(packed, tokens: tokens, cols: config.hidden, rows: config.hidden, p + ".q_proj.weight")
        let k = try project(packed, tokens: tokens, cols: config.hidden, rows: config.kvHeads * d, p + ".k_proj.weight")
        let v = try project(packed, tokens: tokens, cols: config.hidden, rows: config.kvHeads * d, p + ".v_proj.weight")
        let qr = try rotateHead(q, weight: p + ".q_layernorm.weight", tokens: tokens,
                                heads: config.heads, width: width, d: d)
        let kr = try rotateHead(k, weight: p + ".k_layernorm.weight", tokens: tokens,
                                heads: config.kvHeads, width: width, d: d)
        let attn = try scratch(tokens * config.hidden)
        if usesStreamingAttention && tokens > 1024 {
            try streamingAttention(qr, kr, v, into: attn, tokens: tokens)
        } else if useSIMDAttention && d == 64 && config.heads <= 16
            && (768...1024).contains(tokens) && tokens % 32 == 0 {
            try tensorAttention(qr, kr, v, into: attn, tokens: tokens)
        } else {
            let attentionKernel = useSIMDAttention && d == 64 && (256...1024).contains(tokens)
                ? "attention_bidir_simd64" : "attention_bidir"
            try runGroups(attentionKernel,
                          buffers: [(qr, 0), (kr, 1), (v, 2), (attn, 3)],
                          constants: [
                              (UInt32(tokens), 4), (UInt32(config.heads), 5),
                              (UInt32(config.kvHeads), 6), (UInt32(d), 7),
                          ],
                          floats: [(1 / sqrtf(Float(d)), 8)],
                          groups: tokens * config.heads)
        }
        // Q/K/V are dead. The attention output lives beyond both slots
        // used by the following cast and projection.
        scratchIndex = start
        return try linear(attn, tokens: tokens, cols: config.hidden, rows: config.hidden, p + ".out_proj.weight")
    }

    package var patchLimit: Int { usesStreamingAttention ? LFM3ImagePreprocess.maxPatches : 4096 }

    private var usesStreamingAttention: Bool {
        useSIMDAttention && config.heads > 0 && config.hidden / config.heads == 64
            && config.kvHeads > 0 && config.heads.isMultiple(of: config.kvHeads)
    }

    private func streamingAttention(_ q: MTLBuffer, _ k: MTLBuffer, _ v: MTLBuffer,
                                    into out: MTLBuffer, tokens: Int) throws {
        let padded = (tokens + 63) / 64 * 64
        let kvWidth = config.kvHeads * 64
        let cast = try ctx.pipeline("vision_pad_half", in: "vision_attention", metal4: true)
        var packed: [MTLBuffer] = []
        for (buffer, width) in [(q, config.hidden), (k, kvWidth), (v, kvWidth)] {
            let half = try scratch(padded * width / 2)
            try ctx.run(cast, buffers: [(buffer, 0), (half, 1)],
                        constants: [(UInt32(tokens * width), 2)], threads: padded * width)
            packed.append(half)
        }
        let pipeline = try ctx.pipeline("vision_online_attention", in: "vision_attention", metal4: true)
        try ctx.runGroups(pipeline,
                          buffers: [(packed[0], 0), (packed[1], 1), (packed[2], 2), (out, 3)],
                          constants: [(UInt32(tokens), 4), (UInt32(config.heads), 5), (UInt32(config.kvHeads), 6)],
                          groups: ((tokens + 15) / 16) * config.heads, threadsPerGroup: 32)
    }

    private func tensorAttention(_ q: MTLBuffer, _ k: MTLBuffer, _ v: MTLBuffer,
                                 into out: MTLBuffer, tokens: Int) throws {
        let kvWidth = config.kvHeads * 64
        let cast = try mppPipeline("vision_to_half")
        let q16 = try scratch(tokens * config.hidden / 2)
        let k16 = try scratch(tokens * kvWidth / 2)
        let v16 = try scratch(tokens * kvWidth / 2)
        try ctx.run(cast, buffers: [(q, 0), (q16, 1)], threads: tokens * config.hidden)
        try ctx.run(cast, buffers: [(k, 0), (k16, 1)], threads: tokens * kvWidth)
        try ctx.run(cast, buffers: [(v, 0), (v16, 1)], threads: tokens * kvWidth)

        let tiles = tokens / 32
        let scores = try scratch(config.heads * tokens * tokens / 2)
        let shape = [(UInt32(tokens), 3), (UInt32(config.heads), 4), (UInt32(config.kvHeads), 5)]
        try ctx.runGroups(mppPipeline("vision_scores"),
                          buffers: [(q16, 0), (k16, 1), (scores, 2)], constants: shape,
                          groups: config.heads * tiles * tiles, threadsPerGroup: 32)
        try ctx.runGroups(mppPipeline("vision_probabilities"),
                          buffers: [(scores, 0)], constants: [(UInt32(tokens), 1)],
                          groups: config.heads * tokens, threadsPerGroup: 128)
        try ctx.runGroups(mppPipeline("vision_values"),
                          buffers: [(scores, 0), (v16, 1), (out, 2)], constants: shape,
                          groups: config.heads * tiles * 2, threadsPerGroup: 32)
    }

    private func mlp(_ x: MTLBuffer, branch: MTLBuffer, layer i: Int, tokens: Int) throws -> MTLBuffer {
        let d = config.hidden
        let f = config.intermediate
        let p = "\(Self.prefix)layers.\(i).feed_forward"
        let norm = "\(Self.prefix)layers.\(i).ffn_norm.weight"
        let paddedRows = (tokens + 31) / 32 * 32
        if let kernel = fusedFFN {
            // The first operator slot held its normalized input, never its output.
            let activation = try scratch(paddedRows * d / 2)
            try runGroups("vision_residual_pack",
                          buffers: [(x, 0), (branch, 1), (try floatVector(norm), 2), (activation, 3)],
                          constants: [(UInt32(tokens), 4)], floats: [(config.eps, 5)],
                          groups: paddedRows, threadsPerGroup: 128)
            let act = try scratch(paddedRows * f / 2)
            let rowTiles = paddedRows / 32
            let tiles = rowTiles * (f / 32)
            // On the M5 Air a small, odd number of row tiles leaves a
            // longer final wave with 16 SIMD groups per threadgroup.
            let simds = rowTiles < 16 && !rowTiles.isMultiple(of: 2) ? 8 : 16
            let up = try weight(p + ".w1.weight")
            let gate = try weight(p + ".w3.weight")
            try ctx.runGroups(kernel, buffers: [(activation, 0, 0), (up.buffer, up.offset, 1),
                                                (gate.buffer, gate.offset, 2), (act, 0, 3)],
                              constants: [(UInt32(d), 4), (UInt32(f), 5), (UInt32(paddedRows / 32), 6)],
                              groups: (tiles + simds - 1) / simds, threadsPerGroup: simds * 32)
            return try project(act, tokens: tokens, cols: f, rows: d, p + ".w2.weight")
        }
        try addInPlace(x, branch, count: tokens * d)
        let normalized = try rms(x, weight: norm, rows: tokens, n: d)
        let activation = try bf16Activation(normalized, tokens: tokens, cols: d)
        let a = try project(activation, tokens: tokens, cols: d, rows: f, p + ".w1.weight")
        let b = try project(activation, tokens: tokens, cols: d, rows: f, p + ".w3.weight")
        let count = paddedRows * f
        let act = try scratch(count / 2)
        try run("swiglu_bf16", buffers: [(a, 0), (b, 1), (act, 2)],
                constants: [(UInt32(tokens * f), 3)], threads: count, in: "lfm3_ops")
        return try project(act, tokens: tokens, cols: f, rows: d, p + ".w2.weight")
    }

    /// Casts x to BF16, zero-padded to a multiple of 32 rows.
    private func bf16Activation(_ x: MTLBuffer, tokens: Int, cols: Int) throws -> MTLBuffer {
        let mp = (tokens + 31) / 32 * 32
        let packed = try scratch(mp * cols / 2)
        try run("f32_to_bf16", buffers: [(x, 0), (packed, 1)],
                constants: [(UInt32(tokens * cols), 2)], threads: mp * cols, in: "lfm3_ops")
        return packed
    }

    // MARK: - Benchmarks

    /// Scalar-reference projection with explicit input, for kernel A/B tests.
    public func projectScalar(x values: [Float], tokens: Int) throws -> [Float] {
        let d = config.hidden
        let f = config.intermediate
        let w = try weight("\(Self.prefix)layers.0.feed_forward.w1.weight")
        let x = try buffer(values)
        let y = try scratch(tokens * f)
        let pso = try ctx.pipeline("gemv_bf16_mt", in: "vision_ops")
        try ctx.beginBatch()
        var start = 0
        while start < tokens {
            let n = min(8, tokens - start)
            try ctx.runGroups(
                pso,
                buffers: [(w.buffer, w.offset, 0), (x, 0, 1), (y, 0, 2)],
                constants: [(UInt32(f), 3), (UInt32(d), 4), (UInt32(start), 5), (UInt32(n), 6)],
                groups: f,
                threadsPerGroup: 128
            )
            start += 8
        }
        try ctx.endBatch()
        return read(y, count: tokens * f)
    }

    /// Benchmarks one real BF16 FFN up-projection and reports GPU seconds
    /// plus dispatch count.
    public func benchmarkProjection(tokens: Int, repeats: Int = 20) throws -> (seconds: Double, dispatches: Int) {
        let d = config.hidden
        let f = config.intermediate
        let w = try weight("\(Self.prefix)layers.0.feed_forward.w1.weight")
        let x = try buffer((0..<(tokens * d)).map { _ in Float.random(in: -1...1) })
        let y = try scratch(tokens * f)
        let pso = try ctx.pipeline("gemv_bf16_mt", in: "vision_ops")
        let tiles = (tokens + 7) / 8
        try ctx.beginBatch()
        for _ in 0..<repeats {
            var start = 0
            while start < tokens {
                let n = min(8, tokens - start)
                try ctx.runGroups(
                    pso,
                    buffers: [(w.buffer, w.offset, 0), (x, 0, 1), (y, 0, 2)],
                    constants: [
                        (UInt32(f), 3), (UInt32(d), 4),
                        (UInt32(start), 5), (UInt32(n), 6),
                    ],
                    groups: f,
                    threadsPerGroup: 128
                )
                start += 8
            }
        }
        let seconds = try ctx.endBatch() / Double(repeats)
        return (seconds, tiles)
    }

    // MARK: - Forward

    /// Resolve the actual graph's weights, pipelines and scratch on first
    /// use while VideoToolbox decodes. Discard the recording without submitting
    /// GPU work. No dummy input is ever evaluated or added to the cache.
    package func prepareVideo(height: Int, width: Int) throws -> MTLResidencySet? {
        guard weightCache.isEmpty else { return nil }
        guard height > 0, width > 0, height <= patchLimit / width else {
            throw MetalEngineError.imagePatchLimitExceeded(patchLimit)
        }
        guard let placeholder = ctx.device.makeBuffer(length: height * width * 1536 * 4, options: .storageModeShared)
            else { throw MetalEngineError.commandBufferFailed }
        try ctx.beginBatch()
        defer { ctx.discardBatch() }
        _ = try encode(placeholder, height: height, width: width)
        // Ask Metal to page in the mapped weights during frame decoding.
        // The caller holds this hint through the last pair, including errors.
        let desc = MTLResidencySetDescriptor()
        desc.initialCapacity = weightCache.count
        if let weights = try? ctx.device.makeResidencySet(descriptor: desc) {
            for weight in weightCache.values { weights.addAllocation(weight.buffer) }
            weights.commit()
            weights.requestResidency()
            return weights
        }
        return nil
    }

    public func forward(pixels: [Float], height: Int, width: Int) throws -> [Float] {
        let n = height * width
        precondition(pixels.count == n * 1536)
        let limit = patchLimit
        guard n <= limit else { throw MetalEngineError.imagePatchLimitExceeded(limit) }
        try ctx.beginBatch()
        defer { ctx.discardBatch() }
        let y = try encode(buffer(pixels), height: height, width: width)
        lastGPUSeconds = try ctx.endBatch()
        return read(y, count: n / 4 * 2048)
    }

    private func encode(_ pixelBuffer: MTLBuffer, height: Int, width: Int) throws -> MTLBuffer {
        let n = height * width
        let d = config.hidden
        scratchIndex = 0
        // Only the residual survives between layers. Reserve its slot first
        // so the serial encoder can reuse patchifier storage in layer zero.
        let x = try scratch(n * d)
        let layerScratch = scratchIndex
        let patches = try linear(pixelBuffer, tokens: n, cols: 1536, rows: d, Self.prefix + "patchifier.weight")
        _ = try rms(patches, weight: Self.prefix + "embedding_norm.weight", rows: n, n: d, into: x)
        for (i, kind) in config.layerTypes.enumerated() {
            scratchIndex = layerScratch
            let op = kind == "conv"
                ? try convBlock(x, layer: i, height: height, width: width, tokens: n)
                : try attention(x, layer: i, height: height, width: width, tokens: n)
            // Consume the branch before reusing its output slot.
            scratchIndex = layerScratch
            let ffn = try mlp(x, branch: op, layer: i, tokens: n)
            try addInPlace(x, ffn, count: n * d)
        }
        scratchIndex = layerScratch
        // The projector receives the final residual directly. Embedding RMSNorm belongs only after patchification.

        let p = "model.multi_modal_projector."
        let normed = try scratch(n * d)
        try runGroups("layer_norm",
                buffers: [(x, 0), (try floatVector(p + "layer_norm.weight"), 1),
                          (try floatVector(p + "layer_norm.bias"), 2), (normed, 3)],
                constants: [(UInt32(d), 4)], floats: [(1e-5, 5)],
                groups: n, threadsPerGroup: 128)
        let merged = n / 4
        var y = try linear(normed, tokens: merged, cols: 4096, rows: 4096, p + "linear_1.weight")
        let act = try scratch(merged * 4096)
        try run("gelu", buffers: [(y, 0), (act, 1)], threads: merged * 4096)
        y = try linear(act, tokens: merged, cols: 4096, rows: 2048, p + "linear_2.weight")
        return y
    }
}

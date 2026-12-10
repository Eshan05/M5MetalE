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
    private var weightCache: [String: MTLBuffer] = [:]
    private var mppPipeline: MTLComputePipelineState?

    public init(store: OllamaModel, ctx: MetalContext, config: Config = Config()) {
        self.store = store
        self.ctx = ctx
        self.config = config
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
        constexpr int s = 32;
        const int K = int(Kc), N = int(Nc);
        const uint tm = tgid % tilesM, tn = tgid / tilesM;
        auto a = tensor(A + tm * s * K, dextents<int, 2>{K, s}, array<int, 2>{1, K});
        auto b = tensor(B + tn * s * K, dextents<int, 2>{K, s}, array<int, 2>{1, K});
        auto c = tensor(C + tm * s * N + tn * s, dextents<int, 2>{s, s}, array<int, 2>{1, N});
        constexpr auto desc = matmul2d_descriptor(s, s, dynamic_length_v<int>, false, true);
        matmul2d<desc, execution_simdgroup> op;
        op.run(a, b, c);
    }
    """

    // MARK: - Weights

    private func weight(_ name: String) throws -> MTLBuffer {
        if let cached = weightCache[name] { return cached }
        let file = try MappedSafetensors(url: store.url(name))
        let buffer: MTLBuffer = try file.withTensor(name) { _, raw in
            guard let b = ctx.buffer(bytes: raw) else { throw MetalEngineError.commandBufferFailed }
            return b
        }
        weightCache[name] = buffer
        return buffer
    }

    private func floatVector(_ name: String) throws -> MTLBuffer {
        let key = "float:" + name
        if let cached = weightCache[key] { return cached }
        let file = try MappedSafetensors(url: store.url(name))
        let values: [Float] = try file.withTensor(name) { info, raw in
            let count = info.shape.reduce(1, *)
            return (0..<count).map {
                LFM3Model.bf16ToFloat(raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self))
            }
        }
        guard let b = ctx.buffer(values) else { throw MetalEngineError.commandBufferFailed }
        weightCache[key] = b
        return b
    }

    // MARK: - Buffers

    private func scratch(_ floats: Int) throws -> MTLBuffer {
        guard let b = ctx.device.makeBuffer(
            length: floats * MemoryLayout<Float>.stride,
            options: .storageModeShared
        ) else { throw MetalEngineError.commandBufferFailed }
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

    /// y[t] = W x[t] for all tokens, tiled 8 tokens per weight read.
    private func linear(
        _ x: MTLBuffer, tokens: Int, cols: Int, rows: Int, _ name: String
    ) throws -> MTLBuffer {
        let w = try weight(name)
        let y = try scratch(tokens * rows)
        if tokens > 1 {
            let pso = try ctx.pipeline("gemv_bf16_mt", in: "vision_ops")
            var start = 0
            while start < tokens {
                let n = min(8, tokens - start)
                try ctx.runGroups(
                    pso,
                    buffers: [(w, 0, 0), (x, 0, 1), (y, 0, 2)],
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
            buffers: [(w, 0, 0), (x, 0, 1), (y, 0, 2)],
            constants: [(UInt32(rows), 3), (UInt32(cols), 4)],
            groups: rows,
            threadsPerGroup: 128
        )
        return y
    }

    private func rms(_ x: MTLBuffer, weight name: String, rows: Int, n: Int) throws -> MTLBuffer {
        let w = try floatVector(name)
        let out = try scratch(rows * n)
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

    private func convBlock(_ x: MTLBuffer, layer i: Int, height: Int, width: Int, tokens: Int) throws -> MTLBuffer {
        let d = config.hidden
        let p = "\(Self.prefix)layers.\(i).conv"
        let proj = try linear(x, tokens: tokens, cols: d, rows: 3 * d, p + ".in_proj.weight")
        let kernel = try floatVector(p + ".spatial_conv.weight")
        let merged = try scratch(tokens * d)
        try run("vision_conv",
                buffers: [(proj, 0), (kernel, 1), (merged, 2)],
                constants: [(UInt32(height), 3), (UInt32(width), 4), (UInt32(d), 5)],
                threads: tokens * d)
        return try linear(merged, tokens: tokens, cols: d, rows: d, p + ".out_proj.weight")
    }

    private func attention(
        _ x: MTLBuffer, layer i: Int, height: Int, width: Int, tokens: Int
    ) throws -> MTLBuffer {
        let d = config.hidden / config.heads
        let p = "\(Self.prefix)layers.\(i).self_attn"
        var q = try linear(x, tokens: tokens, cols: config.hidden, rows: config.hidden, p + ".q_proj.weight")
        var k = try linear(x, tokens: tokens, cols: config.hidden, rows: config.kvHeads * d, p + ".k_proj.weight")
        let v = try linear(x, tokens: tokens, cols: config.hidden, rows: config.kvHeads * d, p + ".v_proj.weight")
        q = try headNorm(q, weight: p + ".q_layernorm.weight", rows: tokens * config.heads, heads: config.heads, d: d)
        k = try headNorm(k, weight: p + ".k_layernorm.weight", rows: tokens * config.kvHeads, heads: config.kvHeads, d: d)
        let qr = try scratch(tokens * config.hidden)
        let kr = try scratch(tokens * config.kvHeads * d)
        try run("rope2d", buffers: [(q, 0), (qr, 1)],
                constants: [(UInt32(config.heads), 2), (UInt32(width), 3), (UInt32(d), 4)],
                floats: [(config.ropeTheta, 5)], threads: tokens * config.heads)
        try run("rope2d", buffers: [(k, 0), (kr, 1)],
                constants: [(UInt32(config.kvHeads), 2), (UInt32(width), 3), (UInt32(d), 4)],
                floats: [(config.ropeTheta, 5)], threads: tokens * config.kvHeads)
        let attn = try scratch(tokens * config.hidden)
        try runGroups("attention_bidir",
                      buffers: [(qr, 0), (kr, 1), (v, 2), (attn, 3)],
                      constants: [
                          (UInt32(tokens), 4), (UInt32(config.heads), 5),
                          (UInt32(config.kvHeads), 6), (UInt32(d), 7),
                      ],
                      floats: [(1 / sqrtf(Float(d)), 8)],
                      groups: tokens * config.heads)
        return try linear(attn, tokens: tokens, cols: config.hidden, rows: config.hidden, p + ".out_proj.weight")
    }

    private func mlp(_ x: MTLBuffer, layer i: Int, tokens: Int) throws -> MTLBuffer {
        let d = config.hidden
        let f = config.intermediate
        let p = "\(Self.prefix)layers.\(i).feed_forward"
        let activation = try bf16Activation(x, tokens: tokens)
        let a = try mppUp(activation, tokens: tokens, weight: p + ".w1.weight")
        let b = try mppUp(activation, tokens: tokens, weight: p + ".w3.weight")
        let act = try scratch(tokens * f)
        try run("swiglu", buffers: [(a, 0), (b, 1), (act, 2)], threads: tokens * f, in: "lfm3_ops")
        return try linear(act, tokens: tokens, cols: f, rows: d, p + ".w2.weight")
    }

    /// Casts x to BF16, zero-padded to a multiple of 32 rows.
    private func bf16Activation(_ x: MTLBuffer, tokens: Int) throws -> MTLBuffer {
        let k = config.hidden
        let mp = (tokens + 31) / 32 * 32
        let packed = try scratch(mp * k / 2)   // bytes = mp*k*2
        memset(packed.contents(), 0, mp * k * 2)
        try run("f32_to_bf16", buffers: [(x, 0), (packed, 1)], threads: tokens * k)
        return packed
    }

    /// TensorOps up-projection of a prepared BF16 activation.
    private func mppUp(_ activation: MTLBuffer, tokens: Int, weight name: String) throws -> MTLBuffer {
        let n = config.intermediate
        let mp = (tokens + 31) / 32 * 32
        let pso: MTLComputePipelineState
        if let existing = mppPipeline {
            pso = existing
        } else {
            let options = MTLCompileOptions()
            if #available(macOS 26.0, *) {
                options.languageVersion = .version4_0
            } else {
                throw MetalEngineError.commandBufferFailed
            }
            let library = try ctx.device.makeLibrary(source: Self.mppSource, options: options)
            guard let fn = library.makeFunction(name: "proj") else {
                throw MetalEngineError.functionNotFound("proj")
            }
            pso = try ctx.device.makeComputePipelineState(function: fn)
            mppPipeline = pso
        }
        let out = try scratch(mp * n)
        try ctx.runGroups(
            pso,
            buffers: [(activation, 0, 0), (try weight(name), 0, 1), (out, 0, 2)],
            constants: [(UInt32(config.hidden), 3), (UInt32(n), 4), (UInt32(mp / 32), 5)],
            groups: (mp / 32) * (n / 32),
            threadsPerGroup: 32
        )
        return out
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
                buffers: [(w, 0, 0), (x, 0, 1), (y, 0, 2)],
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
                    buffers: [(w, 0, 0), (x, 0, 1), (y, 0, 2)],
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

    public func forward(pixels: [Float], height: Int, width: Int) throws -> [Float] {
        let n = height * width
        let d = config.hidden
        precondition(pixels.count == n * 1536)
        // attention_bidir keeps scores in 4096 floats of threadgroup memory.
        guard n <= 4096 else {
            throw MetalEngineError.commandBufferFailed
        }
        try ctx.beginBatch()
        let pixelBuffer = try buffer(pixels)
        var x = try linear(pixelBuffer, tokens: n, cols: 1536, rows: d, Self.prefix + "patchifier.weight")
        x = try rms(x, weight: Self.prefix + "embedding_norm.weight", rows: n, n: d)
        for (i, kind) in config.layerTypes.enumerated() {
            let normalized = try rms(x, weight: "\(Self.prefix)layers.\(i).operator_norm.weight", rows: n, n: d)
            let op = kind == "conv"
                ? try convBlock(normalized, layer: i, height: height, width: width, tokens: n)
                : try attention(normalized, layer: i, height: height, width: width, tokens: n)
            try addInPlace(x, op, count: n * d)
            let ffnIn = try rms(x, weight: "\(Self.prefix)layers.\(i).ffn_norm.weight", rows: n, n: d)
            let ffn = try mlp(ffnIn, layer: i, tokens: n)
            try addInPlace(x, ffn, count: n * d)
        }
        x = try rms(x, weight: Self.prefix + "embedding_norm.weight", rows: n, n: d)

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
        lastGPUSeconds = try ctx.endBatch()
        return read(y, count: merged * 2048)
    }
}

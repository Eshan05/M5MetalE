import Foundation

/// LFM3 vision tower + multimodal projector, CPU reference.
///
/// Port of Ollama's `mlxrunner/model/lfm3/vision.go`: patchify, 14 hybrid
/// layers (depthwise 3x3 conv or bidirectional GQA with per-head QK RMSNorm
/// and axial 2D RoPE), then the projector
/// (LayerNorm -> 2x2 merge -> 4096 linear -> GELU -> 2048 linear).
public final class LFM3VisionModel {
    public struct Config {
        public var hidden = 1024
        public var heads = 16
        public var kvHeads = 8
        public var intermediate = 2560
        public var eps: Float = 1e-5
        public var merge = 2
        public var kernelSize = 3
        public var ropeTheta: Float = 1e6
        public var layerTypes: [String] = [
            "conv", "conv", "full_attention", "conv", "full_attention", "conv",
            "full_attention", "conv", "full_attention", "conv", "full_attention",
            "conv", "full_attention", "conv",
        ]
        public init() {}
    }

    static let prefix = "model.vision_tower."
    public let config: Config
    private let store: OllamaModel
    private var cache: [String: [Float]] = [:]

    public init(store: OllamaModel, config: Config = Config()) {
        self.store = store
        self.config = config
    }

    // MARK: - Weights

    private func tensor(_ name: String) throws -> [Float] {
        if let cached = cache[name] { return cached }
        let file = try store.open(name)
        let t = try file.tensor(named: name)
        let values: [Float]
        switch t.dtype {
        case "BF16":
            values = t.data.withUnsafeBytes { raw in
                (0..<(raw.count / 2)).map {
                    LFM3Model.bf16ToFloat(raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self))
                }
            }
        case "F32":
            values = t.data.withUnsafeBytes { raw in
                (0..<(raw.count / 4)).map {
                    raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)
                }
            }
        default:
            throw SafetensorsError.badHeader
        }
        cache[name] = values
        return values
    }

    // MARK: - Dense ops

    private func linear(_ x: [Float], tokens: Int, _ name: String) throws -> [Float] {
        let w = try tensor(name + ".weight")
        let inDim = x.count / tokens
        let rows = w.count / inDim
        var y = [Float](repeating: 0, count: tokens * rows)
        x.withUnsafeBufferPointer { xb in
            w.withUnsafeBufferPointer { wb in
                y.withUnsafeMutableBufferPointer { yb in
                    for t in 0..<tokens {
                        let xo = t * inDim
                        for r in 0..<rows {
                            var acc: Float = 0
                            let wo = r * inDim
                            for i in 0..<inDim {
                                acc += wb[wo + i] * xb[xo + i]
                            }
                            yb[t * rows + r] = acc
                        }
                    }
                }
            }
        }
        return y
    }

    private func rms(_ x: [Float], _ name: String) throws -> [Float] {
        let w = try tensor(name)
        let n = w.count
        var y = [Float](repeating: 0, count: x.count)
        for t in 0..<(x.count / n) {
            var sum: Float = 0
            for i in 0..<n { sum += x[t * n + i] * x[t * n + i] }
            let inv = 1 / sqrtf(sum / Float(n) + config.eps)
            for i in 0..<n { y[t * n + i] = x[t * n + i] * inv * w[i] }
        }
        return y
    }

    private func layerNorm(_ x: [Float], _ wName: String, _ bName: String) throws -> [Float] {
        let w = try tensor(wName)
        let b = try tensor(bName)
        let n = w.count
        var y = [Float](repeating: 0, count: x.count)
        for t in 0..<(x.count / n) {
            var mean: Float = 0
            for i in 0..<n { mean += x[t * n + i] }
            mean /= Float(n)
            var variance: Float = 0
            for i in 0..<n { let d = x[t * n + i] - mean; variance += d * d }
            variance /= Float(n)
            let inv = 1 / sqrtf(variance + config.eps)
            for i in 0..<n { y[t * n + i] = (x[t * n + i] - mean) * inv * w[i] + b[i] }
        }
        return y
    }

    // MARK: - Geometry

    private func positionIDs(height: Int, width: Int) -> [(Float, Float)] {
        let m = config.merge
        var out: [(Float, Float)] = []
        for bh in stride(from: 0, to: height, by: m) {
            for bw in stride(from: 0, to: width, by: m) {
                for dh in 0..<m {
                    for dw in 0..<m {
                        out.append((Float(bh + dh), Float(bw + dw)))
                    }
                }
            }
        }
        return out
    }

    private func rotaryAngles(height: Int, width: Int) -> (cos: [Float], sin: [Float]) {
        let headDim = config.hidden / config.heads
        let spatial = headDim / 2
        var invFreq = [Float](repeating: 0, count: spatial / 2)
        for i in invFreq.indices {
            invFreq[i] = powf(config.ropeTheta, -2 * Float(i) / Float(spatial))
        }
        let pos = positionIDs(height: height, width: width)
        var cos = [Float](repeating: 0, count: pos.count * headDim)
        var sin = [Float](repeating: 0, count: pos.count * headDim)
        for (n, p) in pos.enumerated() {
            var angles = [Float](repeating: 0, count: headDim / 2)
            for i in 0..<(headDim / 4) {
                angles[i] = p.0 * invFreq[i]
                angles[headDim / 4 + i] = p.1 * invFreq[i]
            }
            for i in 0..<(headDim / 2) {
                let a = angles[i]
                cos[n * headDim + i] = cosf(a)
                cos[n * headDim + i + headDim / 2] = cosf(a)
                sin[n * headDim + i] = sinf(a)
                sin[n * headDim + i + headDim / 2] = sinf(a)
            }
        }
        return (cos, sin)
    }

    private func rotate(_ x: [Float], tokens: Int, heads: Int, cos: [Float], sin: [Float]) -> [Float] {
        let d = config.hidden / config.heads
        var out = [Float](repeating: 0, count: x.count)
        for t in 0..<tokens {
            for hd in 0..<heads {
                let base = (t * heads + hd) * d
                for i in 0..<(d / 2) {
                    let left = x[base + i]
                    let right = x[base + i + d / 2]
                    let c = cos[t * d + i]
                    let s = sin[t * d + i]
                    out[base + i] = left * c + (-right) * s
                    out[base + i + d / 2] = right * c + left * s
                }
            }
        }
        return out
    }

    // MARK: - Blocks

    private func convForward(_ x: [Float], layer i: Int, height: Int, width: Int) throws -> [Float] {
        let p = "\(Self.prefix)layers.\(i).conv"
        let d = config.hidden
        let n = height * width
        let m = config.merge
        let proj = try linear(x, tokens: n, p + ".in_proj")
        var gateIn = [Float](repeating: 0, count: n * d)
        var gateOut = [Float](repeating: 0, count: n * d)
        var content = [Float](repeating: 0, count: n * d)
        for t in 0..<n {
            for j in 0..<d {
                gateIn[t * d + j] = proj[t * 3 * d + j]
                gateOut[t * d + j] = proj[t * 3 * d + d + j]
                content[t * d + j] = proj[t * 3 * d + 2 * d + j]
            }
        }
        // Permute the flat [N, D] into [H, W, D] exactly as vision.go does.
        var image = [Float](repeating: 0, count: height * width * d)
        for ii in 0..<height {
            for jj in 0..<width {
                let p2 = ii / 2, r = ii % 2, q2 = jj / 2, s = jj % 2
                let src = (p2 * (width / 2) + q2) * 4 + 2 * r + s
                for c in 0..<d {
                    image[(ii * width + jj) * d + c] = gateIn[src * d + c] * content[src * d + c]
                }
            }
        }
        let kernel = try tensor(p + ".spatial_conv.weight")   // [D, 1, 3, 3]
        var convolved = [Float](repeating: 0, count: height * width * d)
        let pad = config.kernelSize / 2
        for ii in 0..<height {
            for jj in 0..<width {
                for c in 0..<d {
                    var acc: Float = 0
                    for kh in 0..<config.kernelSize {
                        for kw in 0..<config.kernelSize {
                            let hi = ii + kh - pad
                            let wi = jj + kw - pad
                            if hi >= 0, hi < height, wi >= 0, wi < width {
                                acc += kernel[c * 9 + kh * 3 + kw] * image[(hi * width + wi) * d + c]
                            }
                        }
                    }
                    convolved[(ii * width + jj) * d + c] = acc
                }
            }
        }
        // Inverse permutation back to [N, D].
        var merged = [Float](repeating: 0, count: n * d)
        for ii in 0..<height {
            for jj in 0..<width {
                let a = ii / 2, b = ii % 2, c = jj / 2, e = jj % 2
                let dst = (a * (width / 2) + c) * 4 + 2 * b + e
                for ch in 0..<d {
                    merged[dst * d + ch] = gateOut[dst * d + ch] * convolved[(ii * width + jj) * d + ch]
                }
            }
        }
        return try linear(merged, tokens: n, p + ".out_proj")
    }

    private func attentionForward(
        _ x: [Float], layer i: Int, cos: [Float], sin: [Float]
    ) throws -> [Float] {
        let p = "\(Self.prefix)layers.\(i).self_attn"
        let n = x.count / config.hidden
        let d = config.hidden / config.heads
        var q = try rms(try linear(x, tokens: n, p + ".q_proj"), p + ".q_layernorm.weight")
        var k = try rms(try linear(x, tokens: n, p + ".k_proj"), p + ".k_layernorm.weight")
        let v = try linear(x, tokens: n, p + ".v_proj")
        q = rotate(q, tokens: n, heads: config.heads, cos: cos, sin: sin)
        k = rotate(k, tokens: n, heads: config.kvHeads, cos: cos, sin: sin)
        let scale = 1 / sqrtf(Float(d))
        let group = config.heads / config.kvHeads
        var out = [Float](repeating: 0, count: n * config.hidden)
        for hd in 0..<config.heads {
            let kv = hd / group
            for t in 0..<n {
                var scores = [Float](repeating: 0, count: n)
                for s in 0..<n {
                    var acc: Float = 0
                    for dd in 0..<d {
                        acc += q[(t * config.heads + hd) * d + dd] * k[(s * config.kvHeads + kv) * d + dd]
                    }
                    scores[s] = acc * scale
                }
                let mx = scores.max() ?? 0
                var sum: Float = 0
                for s in 0..<n { scores[s] = expf(scores[s] - mx); sum += scores[s] }
                for dd in 0..<d {
                    var acc: Float = 0
                    for s in 0..<n {
                        acc += scores[s] / sum * v[(s * config.kvHeads + kv) * d + dd]
                    }
                    out[(t * config.heads + hd) * d + dd] = acc
                }
            }
        }
        return try linear(out, tokens: n, p + ".out_proj")
    }

    private func mlp(_ x: [Float], layer i: Int) throws -> [Float] {
        let p = "\(Self.prefix)layers.\(i).feed_forward"
        let n = x.count / config.hidden
        let a = try linear(x, tokens: n, p + ".w1")
        let b = try linear(x, tokens: n, p + ".w3")
        var act = [Float](repeating: 0, count: a.count)
        for j in act.indices { act[j] = a[j] / (1 + expf(-a[j])) * b[j] }
        return try linear(act, tokens: n, p + ".w2")
    }

    // MARK: - Forward

    public func forward(pixels: [Float], height: Int, width: Int) throws -> [Float] {
        let n = height * width
        precondition(pixels.count == n * 1536)
        guard n <= 4096 else {
            throw MetalEngineError.commandBufferFailed
        }
        var x = try linear(pixels, tokens: n, Self.prefix + "patchifier")
        x = try rms(x, Self.prefix + "embedding_norm.weight")
        let (cos, sin) = rotaryAngles(height: height, width: width)
        for (i, kind) in config.layerTypes.enumerated() {
            let normalized = try rms(x, "\(Self.prefix)layers.\(i).operator_norm.weight")
            let op = kind == "conv"
                ? try convForward(normalized, layer: i, height: height, width: width)
                : try attentionForward(normalized, layer: i, cos: cos, sin: sin)
            let h = zip(x, op).map(+)
            let ffn = try mlp(try rms(h, "\(Self.prefix)layers.\(i).ffn_norm.weight"), layer: i)
            x = zip(h, ffn).map(+)
        }
        // The projector receives the final residual directly. Embedding RMSNorm belongs only after patchification.
        let p = "model.multi_modal_projector."
        x = try layerNorm(x, p + "layer_norm.weight", p + "layer_norm.bias")
        let merged = n / 4
        let wide = [Float](repeating: 0, count: merged * 4096)
        var flat = wide
        for t in 0..<merged {
            for j in 0..<4096 { flat[t * 4096 + j] = x[t * 4096 + j] }
        }
        var y = try linear(flat, tokens: merged, p + "linear_1")
        for j in y.indices {
            y[j] = 0.5 * y[j] * (1 + erf(y[j] / sqrtf(2)))
        }
        return try linear(y, tokens: merged, p + "linear_2")
    }
}

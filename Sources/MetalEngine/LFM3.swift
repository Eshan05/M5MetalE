import Foundation

/// LFM3 text decoder, CPU reference implementation.
///
/// Mirrors the semantics of Ollama's MLX runner (`mlxrunner/model/lfm3`):
/// pre-norm layers with optional sandwich norms, hybrid short-conv /
/// GQA-attention operators, per-head QK RMSNorm, partial-rotary RoPE on full
/// attention layers, per-head sigmoid gates on attention output, and a
/// SwiGLU feed-forward. Tied embeddings double as the LM head.
public struct LFM3Config {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numLayers: Int
    public let numHeads: Int
    public let numKVHeads: Int
    public let headDim: Int
    public let vocabSize: Int
    public let normEps: Float
    public let convLCache: Int
    public let layerTypes: [String]
    public let slidingWindow: Int
    public let tieWordEmbeddings: Bool
    public let useSandwichNorm: Bool
    public let fullRopeTheta: Float
    public let fullPartialRotary: Float
    public let slidingRopeTheta: Float

    public init(textConfig: [String: Any]) throws {
        func int(_ key: String) -> Int { (textConfig[key] as? NSNumber)?.intValue ?? 0 }
        func bool(_ key: String) -> Bool { (textConfig[key] as? NSNumber)?.boolValue ?? false }
        hiddenSize = int("hidden_size")
        intermediateSize = int("intermediate_size")
        numLayers = int("num_hidden_layers")
        numHeads = int("num_attention_heads")
        numKVHeads = int("num_key_value_heads")
        headDim = int("head_dim")
        vocabSize = int("vocab_size")
        normEps = (textConfig["norm_eps"] as? NSNumber)?.floatValue ?? 1e-5
        convLCache = int("conv_L_cache")
        layerTypes = textConfig["layer_types"] as? [String] ?? []
        slidingWindow = int("sliding_window")
        tieWordEmbeddings = bool("tie_word_embeddings")
        useSandwichNorm = bool("use_sandwich_norm")
        let rope = textConfig["rope_parameters"] as? [String: Any] ?? [:]
        let full = rope["full_attention"] as? [String: Any] ?? [:]
        let sliding = rope["sliding_attention"] as? [String: Any] ?? [:]
        fullRopeTheta = (full["rope_theta"] as? NSNumber)?.floatValue ?? 0
        fullPartialRotary = (full["partial_rotary_factor"] as? NSNumber)?.floatValue ?? 1
        slidingRopeTheta = (sliding["rope_theta"] as? NSNumber)?.floatValue ?? 0
        guard hiddenSize > 0, numLayers > 0, layerTypes.count == numLayers else {
            throw SafetensorsError.badHeader
        }
    }
}

struct LFM3Layer {
    let type: String
    let operatorNorm: [Float]
    let postOperatorNorm: [Float]?
    let ffnNorm: [Float]
    let postFFNNorm: [Float]?
    let w1: NVFP4Matrix
    let w2: NVFP4Matrix
    let w3: NVFP4Matrix
    // conv layers
    let inProj: NVFP4Matrix?
    let outProj: NVFP4Matrix?
    let convKernel: [Float]?   // [hidden * kernelLen]
    // attention layers
    let qProj: NVFP4Matrix?
    let kProj: NVFP4Matrix?
    let vProj: NVFP4Matrix?
    let oProj: NVFP4Matrix?
    let gateProj: NVFP4Matrix?
    let qNorm: [Float]?
    let kNorm: [Float]?
}

public final class LFM3Model {
    public let config: LFM3Config
    private let store: OllamaModel
    var embedBits: [UInt16]      // BF16, vocab x hidden
    let embeddingNorm: [Float]
    var layers: [LFM3Layer]
    private let ropeFull: [(cos: [Float], sin: [Float])]
    private let ropeSliding: [(cos: [Float], sin: [Float])]

    public init(modelName: String, maxPositions: Int) throws {
        store = try OllamaModel(name: modelName)
        let configData = try store.rawData("config.json")
        let root = try JSONSerialization.jsonObject(with: configData) as? [String: Any] ?? [:]
        let textConfig = root["text_config"] as? [String: Any] ?? [:]
        config = try LFM3Config(textConfig: textConfig)
        let prefix = "model.language_model"

        let embedFile = try store.open("\(prefix).embed_tokens.weight")
        embedBits = try Self.loadBF16Bits(embedFile, "\(prefix).embed_tokens.weight")
        let normFile = try store.open("\(prefix).embedding_norm.weight")
        embeddingNorm = try Self.loadBF16(normFile, "\(prefix).embedding_norm.weight")

        var built: [LFM3Layer] = []
        for i in 0..<config.numLayers {
            let p = "\(prefix).layers.\(i)"
            let type = config.layerTypes[i]
            let opNorm = try Self.loadBF16(store.open("\(p).operator_norm.weight"), "\(p).operator_norm.weight")
            var postOp: [Float]? = nil
            if config.useSandwichNorm {
                postOp = try Self.loadBF16(store.open("\(p).post_operator_norm.weight"), "\(p).post_operator_norm.weight")
            }
            let ffnNorm = try Self.loadBF16(store.open("\(p).ffn_norm.weight"), "\(p).ffn_norm.weight")
            var postFfn: [Float]? = nil
            if config.useSandwichNorm {
                postFfn = try Self.loadBF16(store.open("\(p).post_ffn_norm.weight"), "\(p).post_ffn_norm.weight")
            }
            let w1 = try NVFP4Matrix.load(from: store, tensor: "\(p).feed_forward.w1.weight")
            let w2 = try NVFP4Matrix.load(from: store, tensor: "\(p).feed_forward.w2.weight")
            let w3 = try NVFP4Matrix.load(from: store, tensor: "\(p).feed_forward.w3.weight")

            var inProj: NVFP4Matrix? = nil
            var outProj: NVFP4Matrix? = nil
            var convKernel: [Float]? = nil
            var qProj: NVFP4Matrix? = nil
            var kProj: NVFP4Matrix? = nil
            var vProj: NVFP4Matrix? = nil
            var oProj: NVFP4Matrix? = nil
            var gateProj: NVFP4Matrix? = nil
            var qNorm: [Float]? = nil
            var kNorm: [Float]? = nil

            if type == "conv" {
                inProj = try NVFP4Matrix.load(from: store, tensor: "\(p).conv.in_proj.weight")
                outProj = try NVFP4Matrix.load(from: store, tensor: "\(p).conv.out_proj.weight")
                convKernel = try Self.loadBF16(store.open("\(p).conv.conv.weight"), "\(p).conv.conv.weight")
            } else {
                qProj = try NVFP4Matrix.load(from: store, tensor: "\(p).self_attn.q_proj.weight")
                kProj = try NVFP4Matrix.load(from: store, tensor: "\(p).self_attn.k_proj.weight")
                vProj = try NVFP4Matrix.load(from: store, tensor: "\(p).self_attn.v_proj.weight")
                oProj = try NVFP4Matrix.load(from: store, tensor: "\(p).self_attn.o_proj.weight")
                gateProj = try NVFP4Matrix.load(from: store, tensor: "\(p).self_attn.gate_proj.weight")
                qNorm = try Self.loadBF16(store.open("\(p).self_attn.q_norm.weight"), "\(p).self_attn.q_norm.weight")
                kNorm = try Self.loadBF16(store.open("\(p).self_attn.k_norm.weight"), "\(p).self_attn.k_norm.weight")
            }
            built.append(LFM3Layer(
                type: type, operatorNorm: opNorm, postOperatorNorm: postOp,
                ffnNorm: ffnNorm, postFFNNorm: postFfn,
                w1: w1, w2: w2, w3: w3,
                inProj: inProj, outProj: outProj, convKernel: convKernel,
                qProj: qProj, kProj: kProj, vProj: vProj, oProj: oProj,
                gateProj: gateProj, qNorm: qNorm, kNorm: kNorm
            ))
        }
        layers = built

        // Precompute RoPE tables (MLX rotate-half convention: pair d with d + headDim/2).
        ropeFull = Self.ropeTable(headDim: config.headDim, theta: config.fullRopeTheta,
                                  partialRotary: config.fullPartialRotary, positions: maxPositions)
        ropeSliding = Self.ropeTable(headDim: config.headDim, theta: config.slidingRopeTheta,
                                     partialRotary: 1, positions: maxPositions)
    }

    // MARK: - Forward

    /// Frees host-side weights once the GPU holds its own copy. The CPU
    /// forward is unusable afterwards.
    public func releaseWeights(dropEmbedding: Bool = false) {
        layers = []
        if dropEmbedding { embedBits = [] }
    }

    /// Logits for the last position of `tokenIDs`.
    public func forward(tokenIDs: [Int], dump: ((String, [Float]) -> Void)? = nil) throws -> [Float] {
        let h = config.hiddenSize
        precondition(!tokenIDs.isEmpty)
        var hidden = [Float](repeating: 0, count: tokenIDs.count * h)
        for (t, id) in tokenIDs.enumerated() {
            for d in 0..<h {
                hidden[t * h + d] = Self.bf16ToFloat(embedBits[id * h + d])
            }
        }
        for (i, layer) in layers.enumerated() {
            try apply(layer: layer, index: i, hidden: &hidden, tokens: tokenIDs.count, dump: dump)
        }
        var last = Array(hidden[(tokenIDs.count - 1) * h ..< tokenIDs.count * h])
        last = rmsNorm(last, embeddingNorm, eps: config.normEps)
        return try logits(h: last)
    }

    private func apply(
        layer: LFM3Layer, index: Int, hidden: inout [Float], tokens: Int,
        dump: ((String, [Float]) -> Void)? = nil
    ) throws {
        let h = config.hiddenSize
        let sliding = layer.type == "sliding_attention"
        var normed = [Float](repeating: 0, count: tokens * h)
        for t in 0..<tokens {
            let row = Array(hidden[t * h ..< (t + 1) * h])
            let n = rmsNorm(row, layer.operatorNorm, eps: config.normEps)
            normed.replaceSubrange(t * h ..< (t + 1) * h, with: n)
        }
        dump?("\(index).normed", normed)
        var op: [Float]
        if layer.type == "conv" {
            op = try convForward(layer, x: normed, tokens: tokens, index: index, dump: dump)
        } else {
            op = try attentionForward(layer, x: normed, tokens: tokens,
                                      rope: sliding ? ropeSliding : ropeFull,
                                      sliding: sliding)
        }
        dump?("\(index).op", op)
        if let post = layer.postOperatorNorm {
            for t in 0..<tokens {
                let row = Array(op[t * h ..< (t + 1) * h])
                op.replaceSubrange(t * h ..< (t + 1) * h, with: rmsNorm(row, post, eps: config.normEps))
            }
        }
        dump?("\(index).op_post", op)
        for i in 0..<(tokens * h) { hidden[i] += op[i] }
        dump?("\(index).h1", hidden)

        var ffnIn = [Float](repeating: 0, count: tokens * h)
        for t in 0..<tokens {
            let row = Array(hidden[t * h ..< (t + 1) * h])
            ffnIn.replaceSubrange(t * h ..< (t + 1) * h, with: rmsNorm(row, layer.ffnNorm, eps: config.normEps))
        }
        dump?("\(index).ffn_in", ffnIn)
        var ffn = [Float](repeating: 0, count: tokens * h)
        for t in 0..<tokens {
            let x = Array(ffnIn[t * h ..< (t + 1) * h])
            let a = layer.w1.matvecCPU(x)
            let b = layer.w3.matvecCPU(x)
            var act = [Float](repeating: 0, count: a.count)
            for j in act.indices { act[j] = silu(a[j]) * b[j] }
            let out = layer.w2.matvecCPU(act)
            ffn.replaceSubrange(t * h ..< (t + 1) * h, with: out)
        }
        dump?("\(index).ffn", ffn)
        if let post = layer.postFFNNorm {
            for t in 0..<tokens {
                let row = Array(ffn[t * h ..< (t + 1) * h])
                ffn.replaceSubrange(t * h ..< (t + 1) * h, with: rmsNorm(row, post, eps: config.normEps))
            }
        }
        dump?("\(index).ffn_post", ffn)
        for i in 0..<(tokens * h) { hidden[i] += ffn[i] }
        dump?("\(index).h2", hidden)
    }

    private func convForward(
        _ layer: LFM3Layer, x: [Float], tokens: Int, index: Int,
        dump: ((String, [Float]) -> Void)? = nil
    ) throws -> [Float] {
        let h = config.hiddenSize
        let kernelLen = config.convLCache
        guard let inProj = layer.inProj, let outProj = layer.outProj, let kernel = layer.convKernel else {
            throw MetalEngineError.commandBufferFailed
        }
        var convInput = [Float](repeating: 0, count: tokens * h)
        var gate = [Float](repeating: 0, count: tokens * h)
        for t in 0..<tokens {
            let row = Array(x[t * h ..< (t + 1) * h])
            let proj = inProj.matvecCPU(row)   // 3h
            if t == 0 { dump?("\(index).conv_proj", proj) }
            for d in 0..<h {
                convInput[t * h + d] = proj[d] * proj[2 * h + d]
                gate[t * h + d] = proj[h + d]
            }
        }
        dump?("\(index).conv_in", convInput)
        dump?("\(index).conv_gate", gate)
        var convRaw = [Float](repeating: 0, count: tokens * h)
        var convOut = [Float](repeating: 0, count: tokens * h)
        for t in 0..<tokens {
            for d in 0..<h {
                var acc: Float = 0
                for k in 0..<kernelLen where t - k >= 0 {
                    // MLX conv1d cross-correlates with left padding, so the
                    // most recent input uses the last kernel tap.
                    acc += kernel[d * kernelLen + (kernelLen - 1 - k)] * convInput[(t - k) * h + d]
                }
                convRaw[t * h + d] = acc
                convOut[t * h + d] = acc * gate[t * h + d]
            }
        }
        dump?("\(index).conv_raw", convRaw)
        dump?("\(index).conv_gated", convOut)
        var out = [Float](repeating: 0, count: tokens * h)
        for t in 0..<tokens {
            let row = Array(convOut[t * h ..< (t + 1) * h])
            let projected = outProj.matvecCPU(row)
            out.replaceSubrange(t * h ..< (t + 1) * h, with: projected)
        }
        return out
    }

    private func attentionForward(
        _ layer: LFM3Layer, x: [Float], tokens: Int,
        rope: [(cos: [Float], sin: [Float])], sliding: Bool
    ) throws -> [Float] {
        let h = config.hiddenSize
        let heads = config.numHeads, kvHeads = config.numKVHeads, d = config.headDim
        guard let qP = layer.qProj, let kP = layer.kProj, let vP = layer.vProj,
              let oP = layer.oProj, let gP = layer.gateProj,
              let qN = layer.qNorm, let kN = layer.kNorm else {
            throw MetalEngineError.commandBufferFailed
        }
        var q = [Float](repeating: 0, count: tokens * heads * d)
        var k = [Float](repeating: 0, count: tokens * kvHeads * d)
        var v = [Float](repeating: 0, count: tokens * kvHeads * d)
        var gate = [Float](repeating: 0, count: tokens * heads)
        for t in 0..<tokens {
            let row = Array(x[t * h ..< (t + 1) * h])
            let qp = qP.matvecCPU(row)
            let kp = kP.matvecCPU(row)
            let vp = vP.matvecCPU(row)
            let gp = gP.matvecCPU(row)
            q.replaceSubrange(t * heads * d ..< (t + 1) * heads * d, with: qp)
            k.replaceSubrange(t * kvHeads * d ..< (t + 1) * kvHeads * d, with: kp)
            v.replaceSubrange(t * kvHeads * d ..< (t + 1) * kvHeads * d, with: vp)
            gate.replaceSubrange(t * heads ..< (t + 1) * heads, with: gp.map { 1 / (1 + expf(-$0)) })
        }
        // per-head RMSNorm + RoPE
        for t in 0..<tokens {
            for hd in 0..<heads {
                let base = (t * heads + hd) * d
                var vec = Array(q[base ..< base + d])
                vec = rmsNorm(vec, qN, eps: config.normEps)
                Self.applyRoPE(&vec, cos: rope[t].cos, sin: rope[t].sin)
                q.replaceSubrange(base ..< base + d, with: vec)
            }
            for hd in 0..<kvHeads {
                let base = (t * kvHeads + hd) * d
                var vec = Array(k[base ..< base + d])
                vec = rmsNorm(vec, kN, eps: config.normEps)
                Self.applyRoPE(&vec, cos: rope[t].cos, sin: rope[t].sin)
                k.replaceSubrange(base ..< base + d, with: vec)
            }
        }
        let scale = 1 / sqrtf(Float(d))
        let group = heads / kvHeads
        var attnOut = [Float](repeating: 0, count: tokens * heads * d)
        for t in 0..<tokens {
            for hd in 0..<heads {
                let kvHead = hd / group
                let lo = sliding ? max(0, t - config.slidingWindow + 1) : 0
                var scores = [Float](repeating: 0, count: t - lo + 1)
                for (idx, s) in (lo...t).enumerated() {
                    var acc: Float = 0
                    for dd in 0..<d {
                        acc += q[(t * heads + hd) * d + dd] * k[(s * kvHeads + kvHead) * d + dd]
                    }
                    scores[idx] = acc * scale
                }
                let maxScore = scores.max() ?? 0
                var sum: Float = 0
                for i in scores.indices { scores[i] = expf(scores[i] - maxScore); sum += scores[i] }
                for i in scores.indices { scores[i] /= sum }
                let outBase = (t * heads + hd) * d
                for dd in 0..<d {
                    var acc: Float = 0
                    for (idx, s) in (lo...t).enumerated() {
                        acc += scores[idx] * v[(s * kvHeads + kvHead) * d + dd]
                    }
                    attnOut[outBase + dd] = acc * gate[t * heads + hd]
                }
            }
        }
        var out = [Float](repeating: 0, count: tokens * h)
        for t in 0..<tokens {
            let row = Array(attnOut[t * h ..< (t + 1) * h])
            out.replaceSubrange(t * h ..< (t + 1) * h, with: oP.matvecCPU(row))
        }
        return out
    }

    func logits(h: [Float]) throws -> [Float] {
        let hidden = config.hiddenSize
        let vocab = config.vocabSize
        var out = [Float](repeating: 0, count: vocab)
        embedBits.withUnsafeBufferPointer { bits in
            for v in 0..<vocab {
                var acc: Float = 0
                let base = v * hidden
                for d in 0..<hidden {
                    acc += Self.bf16ToFloat(bits[base + d]) * h[d]
                }
                out[v] = acc
            }
        }
        return out
    }

    // MARK: - Helpers

    static func bf16ToFloat(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    static func loadBF16Bits(_ file: SafetensorsFile, _ name: String) throws -> [UInt16] {
        let t = try file.tensor(named: name)
        precondition(t.dtype == "BF16")
        return t.data.withUnsafeBytes { raw in
            (0..<(raw.count / 2)).map { raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self) }
        }
    }

    static func loadBF16(_ file: SafetensorsFile, _ name: String) throws -> [Float] {
        try loadBF16Bits(file, name).map(bf16ToFloat)
    }

    static func ropeTable(
        headDim: Int, theta: Float, partialRotary: Float, positions: Int
    ) -> [(cos: [Float], sin: [Float])] {
        let half = headDim / 2
        let rotated = Int(Float(headDim) * partialRotary) / 2
        var invFreq = [Float](repeating: 0, count: half)
        for i in 0..<half {
            invFreq[i] = i < rotated ? powf(theta, -Float(2 * i) / Float(headDim)) : 0
        }
        return (0..<positions).map { pos in
            var c = [Float](repeating: 0, count: half)
            var s = [Float](repeating: 0, count: half)
            for i in 0..<half {
                let angle = Float(pos) * invFreq[i]
                c[i] = cosf(angle)
                s[i] = sinf(angle)
            }
            return (c, s)
        }
    }

    /// MLX rotate-half: pair d with d + headDim/2.
    static func applyRoPE(_ vec: inout [Float], cos: [Float], sin: [Float]) {
        let half = vec.count / 2
        for i in 0..<half {
            let x0 = vec[i]
            let x1 = vec[i + half]
            vec[i] = x0 * cos[i] - x1 * sin[i]
            vec[i + half] = x0 * sin[i] + x1 * cos[i]
        }
    }
}

func rmsNorm(_ x: [Float], _ weight: [Float], eps: Float) -> [Float] {
    var sum: Float = 0
    for v in x { sum += v * v }
    let inv = 1 / sqrtf(sum / Float(x.count) + eps)
    return zip(x, weight).map { $0 * inv * $1 }
}

func silu(_ x: Float) -> Float {
    x / (1 + expf(-x))
}

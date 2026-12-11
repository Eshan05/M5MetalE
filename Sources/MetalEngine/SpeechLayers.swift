import Accelerate
import Foundation

public enum SpeechError: Error {
    case invalidInput, invalidWeight(String), nonFinite, frameLimit, emptyAudio
}

// LFM3 Omni speech tensors stay dense. One bank is shared by consecutive
// utterances. The autoregressive backbone continues to use its Metal weights.
final class SpeechWeights {
    let store: OllamaModel
    private var data: [String: [Float]] = [:]

    init(_ store: OllamaModel) { self.store = store }

    func load(_ name: String, _ shape: [Int]) throws -> [Float] {
        if let cached = data[name] { return cached }
        let t = try store.open(name).tensor(named: name)
        let n = shape.reduce(1, *)
        guard t.shape == shape, (t.dtype == "BF16" && t.data.count == n * 2)
                || (t.dtype == "F32" && t.data.count == n * 4) else { throw SpeechError.invalidWeight(name) }
        let w: [Float] = t.data.withUnsafeBytes { bytes in
            if t.dtype == "F32" { return Array(bytes.bindMemory(to: Float.self)) }
            return bytes.bindMemory(to: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
        }
        data[name] = w
        return w
    }

    func linear(_ x: [Float], _ prefix: String, _ width: Int, _ output: Int, bias: Bool = false) throws -> [Float] {
        let w = try load(prefix + ".weight", [output, width])
        var y = Self.multiply(x, w, width, output)
        if bias {
            let b = try load(prefix + ".bias", [output])
            for i in y.indices { y[i] += b[i % output] }
        }
        return y
    }

    static func multiply(_ x: [Float], _ w: [Float], _ width: Int, _ output: Int) -> [Float] {
        let count = x.count / width
        var y = [Float](repeating: 0, count: count * output)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    Int32(count), Int32(output), Int32(width), 1, x, Int32(width), w,
                    Int32(width), 0, &y, Int32(output))
        return y
    }

    func norm(_ x: [Float], _ name: String, _ width: Int) throws -> [Float] {
        let weight = try load(name + ".weight", [width])
        var y = x
        for base in stride(from: 0, to: x.count, by: width) {
            var sum: Float = 0
            for i in 0..<width { sum += x[base+i] * x[base+i] }
            let gain = 1 / sqrtf(sum / Float(width) + 1e-5)
            for i in 0..<width { y[base+i] *= gain * weight[i] }
        }
        return y
    }
}

/// The depth trunk attends across all 12 slots in a frame. The waveform
/// decoder instead carries a causal window of 30 spectral rows per layer.
final class SpeechStack {
    private let w: SpeechWeights
    private let depth: Bool
    private var state: [Int: [Float]] = [:]
    private var values: [Int: [Float]] = [:]
    private var offset = 0
    private var width: Int { depth ? 1024 : 512 }

    init(_ w: SpeechWeights, depth: Bool) {
        self.w = w
        self.depth = depth
    }

    private func rotary(_ x: inout [Float], heads: Int, size: Int) {
        for h in 0..<(x.count / size) {
            let pos = Float(offset + h / heads)
            for j in 0..<(size/2) {
                let angle = pos * powf(1e6, -2 * Float(j) / Float(size))
                let a = h * size + j, b = a + size/2
                let c = cosf(angle), s = sinf(angle)
                (x[a], x[b]) = (x[a]*c - x[b]*s, x[b]*c + x[a]*s)
            }
        }
    }

    private func attention(_ x: [Float], _ p: String, _ i: Int) throws -> [Float] {
        let d = depth ? 32 : 64, heads = width / d, kv = heads / 4
        let n = x.count / width
        var q = try w.norm(w.linear(x, p+"q_proj", width, width), p+"q_norm", d)
        var k = try w.norm(w.linear(x, p+"k_proj", width, kv*d), p+"k_norm", d)
        rotary(&q, heads: heads, size: d)
        rotary(&k, heads: kv, size: d)
        let gate = try w.linear(x, p+"gate_proj", width, heads)
        let old = state[i] ?? []
        let keys = old + k
        let v = try (values[i] ?? []) + w.linear(x, p+"v_proj", width, kv*d)
        let past = old.count / (kv*d)
        var y = [Float](repeating: 0, count: x.count)
        var scores = [Float](repeating: 0, count: past+n)
        for t in 0..<n {
            let end = depth ? n : past + t + 1
            let visible = (depth ? 0 : max(0, end-30))..<end
            for h in 0..<heads {
                let a = (t * heads + h) * d
                var best = -Float.infinity
                for s in visible {
                    let b = (s * kv + h / 4) * d
                    var z: Float = 0
                    for j in 0..<d { z += q[a+j] * keys[b+j] }
                    scores[s] = z / sqrtf(Float(d))
                    best = max(best, scores[s])
                }
                var sum: Float = 0
                for s in visible {
                    let weight = expf(scores[s] - best)
                    let b = (s * kv + h / 4) * d
                    sum += weight
                    for j in 0..<d { y[a+j] += weight * v[b+j] }
                }
                let gain = 1 / (sum * (1 + expf(-gate[t*heads+h])))
                for j in 0..<d { y[a+j] *= gain }
            }
        }
        if !depth {
            state[i] = Array(keys.suffix(29 * kv * d))
            values[i] = Array(v.suffix(29 * kv * d))
        }
        return try w.linear(y, p+"o_proj", width, width)
    }

    private func conv(_ x: [Float], _ p: String, _ i: Int) throws -> [Float] {
        let a = try w.linear(x, p+"in_proj", width, width*3)
        let kernel = try w.load(p+"conv.weight", [width, 1, 7])
        var history = state[i] ?? [Float](repeating: 0, count: 6*width)
        var y = [Float](repeating: 0, count: x.count)
        for t in 0..<(x.count/width) {
            for j in 0..<width {
                let b = t*3*width + j
                history.append(a[b] * a[b+2*width])
                var sum: Float = 0
                for k in 0..<7 { sum += history[(t+k)*width+j] * kernel[j*7+k] }
                y[t*width+j] = sum * a[b+width]
            }
        }
        state[i] = Array(history.suffix(6*width))
        return try w.linear(y, p+"out_proj", width, width)
    }

    func run(_ input: [Float]) throws -> [Float] {
        let prefix = depth ? "model.depth_decoder.model." : "codec.decoder.lfm."
        let f = depth ? 2816 : 2304
        var x = input
        for i in 0..<(depth ? 3 : 8) {
            let p = prefix+"layers.\(i)."
            let z = try w.norm(x, p+"operator_norm", width)
            var op = try depth || w.store.tensorURLs[p+"conv.conv.weight"] == nil
                ? attention(z, p+"self_attn.", i) : conv(z, p+"conv.", i)
            if !depth { op = try w.norm(op, p+"post_operator_norm", width) }
            vDSP.add(x, op, result: &x)
            let u = try w.norm(x, p+"ffn_norm", width)
            var a = try w.linear(u, p+"feed_forward.w1", width, f)
            let b = try w.linear(u, p+"feed_forward.w3", width, f)
            for j in a.indices { a[j] = a[j] * b[j] / (1 + expf(-a[j])) }
            var ff = try w.linear(a, p+"feed_forward.w2", f, width)
            if !depth { ff = try w.norm(ff, p+"post_ffn_norm", width) }
            vDSP.add(x, ff, result: &x)
        }
        if !depth { offset += input.count / width }
        return try w.norm(x, prefix+"embedding_norm", width)
    }
}

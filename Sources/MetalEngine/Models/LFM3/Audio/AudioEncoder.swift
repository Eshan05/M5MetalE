import Foundation
import Accelerate

/// LFM3 Omni audio encoder and projector.
///
/// Port of Ollama's `mlxrunner/model/lfm3/lfm3audio/encoder.go`: a conv
/// downsampler over the (mel, time) plane, 17 hybrid short-conv / sliding
/// window attention layers, an embedding norm, and the audio projector.
public final class LFM3AudioEncoder {
    public struct Config {
        public var hidden = 768
        public var intermediate = 2560
        public var heads = 8
        public var kvHeads = 4
        public var headDim = 96
        public var eps: Float = 1e-5
        public var convKernel = 3
        public var slidingWindow = 32
        public var ropeTheta: Float = 1e6
        public var convChannels = 256
        public var melBins = 128
        public var outputSize = 2048
        public var layerTypes: [String] = [
            "conv", "conv", "full_attention", "conv", "conv", "full_attention",
            "conv", "conv", "full_attention", "conv", "conv", "full_attention",
            "conv", "conv", "full_attention", "full_attention", "full_attention",
        ]
        public init() {}
    }

    static let encoderPrefix = "model.audio_encoder.lfm."
    static let downsamplePrefix = "model.audio_encoder.downsample."
    static let projectorPrefix = "model.audio_projector."

    public let config: Config
    private let store: OllamaModel
    private var cache: [String: [Float]] = [:]
    private var linearWeights: [String: MappedSafetensors] = [:]
    private var linearScratch: [Float] = []
    private var tensorOps: AudioTensorOps?
    private var canUseTensorOps: Bool

    public init(store: OllamaModel, config: Config = Config(), useTensorOps: Bool = true) {
        self.store = store
        self.config = config
        canUseTensorOps = useTensorOps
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
                (0..<(raw.count / 4)).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
            }
        default:
            throw SafetensorsError.badHeader
        }
        cache[name] = values
        return values
    }

    private func has(_ name: String) -> Bool {
        store.tensorURLs[name] != nil
    }

    // MARK: - Dense ops

    /// SGEMM needs FP32, but the full encoder does not need to keep decoded
    /// weights. Borrow the BF16 mapping and widen one matrix at a time.
    private func withLinearWeight<T>(_ name: String, _ body: (UnsafeBufferPointer<Float>) -> T) throws -> T {
        if let values = cache[name] { return values.withUnsafeBufferPointer(body) }
        let file: MappedSafetensors
        if let mapped = linearWeights[name] {
            file = mapped
        } else {
            file = try MappedSafetensors(url: store.url(name))
            if try file.info(name).dtype != "BF16" {
                return try tensor(name).withUnsafeBufferPointer(body)
            }
            linearWeights[name] = file
        }
        return try file.withTensor(name) { _, raw in
            guard !raw.isEmpty, raw.count.isMultiple(of: 2) else { throw SafetensorsError.badHeader }
            let count = raw.count / 2
            if linearScratch.count < count {
                linearScratch = [Float](repeating: 0, count: count)
            }
            return linearScratch.withUnsafeMutableBufferPointer { scratch in
                let bytes = UnsafeMutableRawBufferPointer(scratch)
                var index = 0
                while index + 8 <= count {
                    let packed = raw.loadUnaligned(fromByteOffset: index * 2, as: SIMD8<UInt16>.self)
                    let widened = SIMD8<UInt32>(truncatingIfNeeded: packed) &<< 16
                    withUnsafeBytes(of: widened) { source in
                        bytes[(index * 4)..<((index + 8) * 4)].copyBytes(from: source)
                    }
                    index += 8
                }
                for i in index..<count {
                    scratch[i] = LFM3Model.bf16ToFloat(raw.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
                }
                return body(UnsafeBufferPointer(start: scratch.baseAddress, count: count))
            }
        }
    }

    private func linear(_ x: [Float], tokens: Int, _ name: String) throws -> [Float] {
        let bias = has(name + ".bias") ? try tensor(name + ".bias") : []
        // Stored weights may have trailing singleton dimensions.
        return try withLinearWeight(name + ".weight") {
            Self.dense(x, positions: tokens, inputWidth: x.count / tokens, weight: $0, bias: bias)
        }
    }

    private static func dense(
        _ x: [Float], positions: Int, inputWidth: Int, weight: UnsafeBufferPointer<Float>, bias: [Float]
    ) -> [Float] {
        let rows = weight.count / inputWidth
        var y = [Float](repeating: 0, count: positions * rows)
        x.withUnsafeBufferPointer { xb in
            y.withUnsafeMutableBufferPointer { yb in
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    Int32(positions), Int32(rows), Int32(inputWidth),
                    1, xb.baseAddress, Int32(inputWidth),
                    weight.baseAddress, Int32(inputWidth),
                    0, yb.baseAddress, Int32(rows)
                )
            }
        }
        if !bias.isEmpty {
            for t in 0..<positions {
                for r in 0..<rows { y[t * rows + r] += bias[r] }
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

    private func layerNorm(_ x: [Float], weight wName: String, bias bName: String) throws -> [Float] {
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

    private static func applySiLU(_ values: inout [Float]) {
        guard !values.isEmpty else { return }
        // Bound temporary storage while vectorizing the large feature maps.
        let blockSize = min(8192, values.count)
        var negative = [Float](repeating: 0, count: blockSize)
        var denominator = negative
        var one: Float = 1
        values.withUnsafeMutableBufferPointer { buffer in
            negative.withUnsafeMutableBufferPointer { neg in
                denominator.withUnsafeMutableBufferPointer { denom in
                    for first in stride(from: 0, to: buffer.count, by: blockSize) {
                        let count = min(blockSize, buffer.count - first)
                        var vectorCount = Int32(count)
                        let length = vDSP_Length(count)
                        let source = buffer.baseAddress! + first
                        vDSP_vneg(source, 1, neg.baseAddress!, 1, length)
                        vvexpf(denom.baseAddress!, neg.baseAddress!, &vectorCount)
                        vDSP_vsadd(denom.baseAddress!, 1, &one, denom.baseAddress!, 1, length)
                        vDSP_vdiv(denom.baseAddress!, 1, source, 1, source, 1, length)
                    }
                }
            }
        }
    }

    // MARK: - Downsampler

    /// 2D conv, channels-last [1, H, W, C], stride 2, padding 1, groups.
    private func conv2d(
        _ input: [Float], height: Int, width: Int, channels: Int,
        weightName: String, groups: Int
    ) throws -> (values: [Float], height: Int, width: Int, channels: Int) {
        let w = try tensor(weightName + ".weight")   // [out, in/groups, 3, 3]
        let bias = try tensor(weightName + ".bias")
        let outChannels = bias.count
        let inPerGroup = channels / groups
        let outH = (height + 2 - 3) / 2 + 1
        let outW = (width + 2 - 3) / 2 + 1
        if channels == 1 && groups == 1 {
            var patches = [Float](repeating: 0, count: outH * outW * 9)
            for oh in 0..<outH {
                for ow in 0..<outW {
                    let patch = (oh * outW + ow) * 9
                    for kh in 0..<3 {
                        let ih = oh * 2 + kh - 1
                        if ih < 0 || ih >= height { continue }
                        for kw in 0..<3 {
                            let iw = ow * 2 + kw - 1
                            if iw >= 0 && iw < width {
                                patches[patch + kh * 3 + kw] = input[ih * width + iw]
                            }
                        }
                    }
                }
            }
            let out = w.withUnsafeBufferPointer {
                Self.dense(patches, positions: outH * outW, inputWidth: 9, weight: $0, bias: bias)
            }
            return (out, outH, outW, outChannels)
        }
        if groups == channels && channels == outChannels {
            let out = Self.depthwiseConv2d(
                input, height: height, width: width, channels: channels,
                weight: w, bias: bias, outHeight: outH, outWidth: outW
            )
            return (out, outH, outW, outChannels)
        }
        var out = [Float](repeating: 0, count: outH * outW * outChannels)
        for oh in 0..<outH {
            for ow in 0..<outW {
                for oc in 0..<outChannels {
                    let group = oc / (outChannels / groups)
                    var acc: Float = 0
                    for ic in 0..<inPerGroup {
                        let inCh = group * inPerGroup + ic
                        for kh in 0..<3 {
                            for kw in 0..<3 {
                                let ih = oh * 2 + kh - 1
                                let iw = ow * 2 + kw - 1
                                if ih >= 0, ih < height, iw >= 0, iw < width {
                                    acc += w[((oc * inPerGroup + ic) * 3 + kh) * 3 + kw]
                                        * input[(ih * width + iw) * channels + inCh]
                                }
                            }
                        }
                    }
                    out[(oh * outW + ow) * outChannels + oc] = acc + bias[oc]
                }
            }
        }
        return (out, outH, outW, outChannels)
    }

    private static func depthwiseConv2d(
        _ input: [Float], height: Int, width: Int, channels: Int,
        weight: [Float], bias: [Float], outHeight: Int, outWidth: Int
    ) -> [Float] {
        // Each tap now has contiguous channel weights, like the input.
        let tapWeights = (0..<9).flatMap { tap in (0..<channels).map { weight[$0 * 9 + tap] } }
        let count = vDSP_Length(channels)
        var out = [Float](repeating: 0, count: outHeight * outWidth * channels)
        input.withUnsafeBufferPointer { source in
            tapWeights.withUnsafeBufferPointer { weights in
                bias.withUnsafeBufferPointer { offsets in
                    out.withUnsafeMutableBufferPointer { result in
                        for oh in 0..<outHeight {
                            for ow in 0..<outWidth {
                                let target = result.baseAddress! + (oh * outWidth + ow) * channels
                                for kh in 0..<3 {
                                    let ih = oh * 2 + kh - 1
                                    if ih < 0 || ih >= height { continue }
                                    for kw in 0..<3 {
                                        let iw = ow * 2 + kw - 1
                                        if iw < 0 || iw >= width { continue }
                                        let sample = source.baseAddress! + (ih * width + iw) * channels
                                        let kernel = weights.baseAddress! + (kh * 3 + kw) * channels
                                        vDSP_vma(sample, 1, kernel, 1, target, 1, target, 1, count)
                                    }
                                }
                                vDSP_vadd(target, 1, offsets.baseAddress!, 1, target, 1, count)
                            }
                        }
                    }
                }
            }
        }
        return out
    }

    /// Applies a channel-mixing linear to a channels-last tensor.
    private func channelLinear(
        _ input: [Float], positions: Int, inChannels: Int, _ name: String
    ) throws -> [Float] {
        try linear(input, tokens: positions, name)
    }

    func downsample(_ features: [Float], melBins: Int, frames: Int) throws -> (values: [Float], tokens: Int) {
        let p = Self.downsamplePrefix
        var h = features
        var height = melBins, width = frames, channels = 1
        // conv_in
        var r = try conv2d(h, height: height, width: width, channels: channels,
                           weightName: p + "conv_in", groups: 1)
        h = r.values; height = r.height; width = r.width; channels = r.channels
        Self.applySiLU(&h)
        // conv_mid + lin_mid
        r = try conv2d(h, height: height, width: width, channels: channels,
                       weightName: p + "conv_mid", groups: config.convChannels)
        h = r.values; height = r.height; width = r.width; channels = r.channels
        h = try channelLinear(h, positions: height * width, inChannels: channels, p + "lin_mid")
        Self.applySiLU(&h)
        // conv_end + lin_end
        r = try conv2d(h, height: height, width: width, channels: channels,
                       weightName: p + "conv_end", groups: config.convChannels)
        h = r.values; height = r.height; width = r.width; channels = r.channels
        h = try channelLinear(h, positions: height * width, inChannels: channels, p + "lin_end")
        Self.applySiLU(&h)
        // [1, mel, tokens, ch] -> [tokens, ch * mel]
        let tokens = width
        var flat = [Float](repeating: 0, count: tokens * channels * height)
        for t in 0..<tokens {
            for c in 0..<channels {
                for m in 0..<height {
                    flat[t * (channels * height) + c * height + m] = h[(m * width + t) * channels + c]
                }
            }
        }
        let out = try channelLinear(flat, positions: tokens, inChannels: channels * height, p + "lin_out")
        return (out, tokens)
    }

    // MARK: - Blocks

    final class AudioState {
        var position = 0
        var history = [String: [Float]]()
    }

    private func shortConv(_ x: [Float], tokens: Int, _ prefix: String, state: AudioState?) throws -> [Float] {
        let d = config.hidden
        let prior = state?.history[prefix] ?? []
        let start = prior.count / (3*d)
        let current = try linear(x, tokens: tokens, prefix + ".in_proj")
        let proj = prior.isEmpty ? current : prior + current
        let kernel = try tensor(prefix + ".conv.weight")   // [D, 1, K]
        let k = config.convKernel
        state?.history[prefix] = Array(proj.suffix((k-1)*3*d))
        var y = [Float](repeating: 0, count: tokens * d)
        for t in 0..<tokens {
            for ch in 0..<d {
                var acc: Float = 0
                for kk in 0..<k where t + start - kk >= 0 {
                    let b = proj[(t + start - kk) * 3 * d + ch]
                    let v = proj[(t + start - kk) * 3 * d + 2 * d + ch]
                    acc += kernel[ch * k + (k - 1 - kk)] * b * v
                }
                y[t * d + ch] = acc * proj[(t + start) * 3 * d + d + ch]
            }
        }
        return try linear(y, tokens: tokens, prefix + ".out_proj")
    }

    private func attention(
        _ x: [Float], tokens: Int, _ prefix: String, state: AudioState?, rotary: [(cos: [Float], sin: [Float])]
    ) throws -> [Float] {
        let hd = config.headDim
        let heads = config.heads, kv = config.kvHeads
        var q = try rms(try linear(x, tokens: tokens, prefix + ".q_proj"), prefix + ".q_layernorm.weight")
        var k = try rms(try linear(x, tokens: tokens, prefix + ".k_proj"), prefix + ".k_layernorm.weight")
        let v = try linear(x, tokens: tokens, prefix + ".v_proj")
        Self.rotate(&q, heads: heads, headDim: hd, rotary: rotary)
        Self.rotate(&k, heads: kv, headDim: hd, rotary: rotary)

        let oldK = state?.history[prefix + ".k"] ?? []
        let oldV = state?.history[prefix + ".v"] ?? []
        let start = oldK.count / (hd * kv)
        let keep = (config.slidingWindow - 1) * hd * kv
        let keysWithHistory = oldK.isEmpty ? k : oldK + k
        let valuesWithHistory = oldV.isEmpty ? v : oldV + v
        state?.history[prefix + ".k"] = Array(keysWithHistory.suffix(keep))
        state?.history[prefix + ".v"] = Array(valuesWithHistory.suffix(keep))
        let group = heads / kv
        let scale = 1 / sqrtf(Float(hd))
        let width = vDSP_Length(hd)
        var scores = [Float](repeating: 0, count: min(tokens + start, config.slidingWindow))
        var out = [Float](repeating: 0, count: tokens * heads * hd)
        q.withUnsafeBufferPointer { queries in
            keysWithHistory.withUnsafeBufferPointer { keys in
                valuesWithHistory.withUnsafeBufferPointer { values in
                    out.withUnsafeMutableBufferPointer { output in
                        for h in 0..<heads {
                            let kvh = h / group
                            for t in 0..<tokens {
                                let first = max(0, t + start - config.slidingWindow + 1)
                                let count = t + start - first + 1
                                let row = (t * heads + h) * hd
                                let query = queries.baseAddress! + row
                                var maximum = -Float.infinity
                                for i in 0..<count {
                                    let key = keys.baseAddress! + ((first + i) * kv + kvh) * hd
                                    var score: Float = 0
                                    vDSP_dotpr(query, 1, key, 1, &score, width)
                                    scores[i] = score * scale
                                    maximum = max(maximum, scores[i])
                                }
                                var sum: Float = 0
                                for i in 0..<count {
                                    scores[i] = expf(scores[i] - maximum)
                                    sum += scores[i]
                                }
                                let target = output.baseAddress! + row
                                for i in 0..<count {
                                    var coefficient = scores[i] / sum
                                    let value = values.baseAddress! + ((first + i) * kv + kvh) * hd
                                    vDSP_vsma(value, 1, &coefficient, target, 1, target, 1, width)
                                }
                            }
                        }
                    }
                }
            }
        }
        return try linear(out, tokens: tokens, prefix + ".out_proj")
    }

    private static func rotate(
        _ rows: inout [Float], heads: Int, headDim: Int, rotary: [(cos: [Float], sin: [Float])]
    ) {
        let half = headDim / 2
        for (t, (cosine, sine)) in rotary.enumerated() {
            for head in 0..<heads {
                let offset = (t * heads + head) * headDim
                for i in 0..<half {
                    let first = rows[offset + i]
                    let second = rows[offset + i + half]
                    rows[offset + i] = first * cosine[i] - second * sine[i]
                    rows[offset + i + half] = first * sine[i] + second * cosine[i]
                }
            }
        }
    }

    private func mlp(_ x: [Float], tokens: Int, _ prefix: String) throws -> [Float] {
        var activation = try linear(x, tokens: tokens, prefix + ".w1")
        let gate = try linear(x, tokens: tokens, prefix + ".w3")
        Self.applySiLU(&activation)
        activation.withUnsafeMutableBufferPointer { values in
            gate.withUnsafeBufferPointer { weights in
                vDSP_vmul(values.baseAddress!, 1, weights.baseAddress!, 1,
                          values.baseAddress!, 1, vDSP_Length(values.count))
            }
        }
        return try linear(activation, tokens: tokens, prefix + ".w2")
    }

    // MARK: - Forward

    /// Runs the CPU audio encoder alongside an independent operation on the
    /// caller's thread. The encoder remains exclusive until both complete.
    public func forward<T>(
        features: [Float], melBins: Int, frames: Int, alongside other: () throws -> T
    ) throws -> (audio: (values: [Float], tokens: Int), other: T) {
        let work = AudioEncodingWork {
            let downsampled = try self.downsample(features, melBins: melBins, frames: frames)
            return try self.encode(downsampled, using: nil)
        }
        let group = DispatchGroup()
        DispatchQueue.global(qos: .userInitiated).async(group: group) { work.run() }
        let otherResult = Result(catching: other)
        group.wait()
        return (try work.output(), try otherResult.get())
    }

    // Kept throwing so parity checks exercise Metal directly, without fallback.
    func encodeWholeClip(_ features: [Float], frames: Int, using gpu: AudioTensorOps) throws -> (values: [Float], tokens: Int) {
        let h = try gpu.wholeClip(features, frames: frames, kinds: config.layerTypes, tensor: tensor)
        return try project(h, tokens: (frames + 7) / 8)
    }

    /// Encodes [mel, frames] features into [tokens, 2048] decoder embeddings.
    public func forward(features: [Float], melBins: Int, frames: Int) throws -> (values: [Float], tokens: Int) {
        // Complete clips can keep the encoder residual on the GPU. The
        // parallel image path and stateful chunks have different scheduling.
        if canUseTensorOps, (121...2048).contains(frames), melBins == 128,
           config.hidden == 768, config.convChannels == 256, config.convKernel == 3,
           config.heads == 8, config.kvHeads == 4, config.headDim == 96,
           config.slidingWindow == 32, config.eps == 1e-5, config.ropeTheta == 1e6,
           config.layerTypes == Config().layerTypes {
            do {
                let gpu = try tensorOps ?? AudioTensorOps(store: store)
                tensorOps = gpu
                return try encodeWholeClip(features, frames: frames, using: gpu)
            } catch {
                disableAccelerator()
            }
        }
        let downsampled = try downsample(features, melBins: melBins, frames: frames)
        // Keep short clips on the low-overhead CPU path. The measured Metal
        // path covers 64 to 256 encoder tokens, independent of transcript or prompt.
        if let accelerator = accelerator(for: downsampled.tokens) {
            do {
                return try encode(downsampled, using: accelerator)
            } catch {
                disableAccelerator()
            }
        }
        return try encode(downsampled, using: nil)
    }

    func accelerator(for tokens: Int) -> AudioTensorOps? {
        guard canUseTensorOps, (64...256).contains(tokens) else { return nil }
        do {
            if tensorOps == nil { tensorOps = try AudioTensorOps(store: store) }
            return tensorOps
        } catch {
            disableAccelerator()
            return nil
        }
    }

    func disableAccelerator() {
        tensorOps = nil
        canUseTensorOps = false
    }

    func encode(
        _ ds: (values: [Float], tokens: Int), using accelerator: AudioTensorOps?, state: AudioState? = nil
    ) throws -> (values: [Float], tokens: Int) {
        var h = ds.values
        let tokens = ds.tokens
        let d = config.hidden
        let start = state?.position ?? 0
        let table = LFM3Model.ropeTable(
            headDim: config.headDim, theta: config.ropeTheta, partialRotary: 1, positions: start + tokens
        )
        let rotary = start == 0 ? table : Array(table.suffix(tokens))
        state?.position += tokens
        for (i, kind) in config.layerTypes.enumerated() {
            let p = "\(Self.encoderPrefix)layers.\(i)"
            let normed = try rms(h, p + ".operator_norm.weight")
            let op = kind == "conv"
                ? try shortConv(normed, tokens: tokens, p + ".conv", state: state)
                : try attention(normed, tokens: tokens, p + ".self_attn", state: state, rotary: rotary)
            for j in 0..<(tokens * d) { h[j] += op[j] }
            let ffnIn = try rms(h, p + ".ffn_norm.weight")
            let prefix = p + ".feed_forward"
            let ffn = try accelerator?.feedForward(ffnIn, positions: tokens, prefix: prefix)
                ?? mlp(ffnIn, tokens: tokens, prefix)
            for j in 0..<(tokens * d) { h[j] += ffn[j] }
        }
        return try project(h, tokens: tokens)
    }

    private func project(_ encoded: [Float], tokens: Int) throws -> (values: [Float], tokens: Int) {
        var h = try rms(encoded, Self.encoderPrefix + "embedding_norm.weight")
        let p = Self.projectorPrefix
        h = try layerNorm(h, weight: p + "layer_norm.weight", bias: p + "layer_norm.bias")
        h = try linear(h, tokens: tokens, p + "linear_1")
        for j in h.indices { h[j] = 0.5 * h[j] * (1 + erf(h[j] / sqrtf(2))) }
        h = try linear(h, tokens: tokens, p + "linear_2")
        return (h, tokens)
    }
}

/// The submitted operation writes the result exactly once. The caller reads
/// it only after the associated dispatch group has completed.
private final class AudioEncodingWork: @unchecked Sendable {
    private let encode: () throws -> (values: [Float], tokens: Int)
    private var result: Result<(values: [Float], tokens: Int), Error>?

    init(encode: @escaping () throws -> (values: [Float], tokens: Int)) {
        self.encode = encode
    }

    func run() {
        result = Result(catching: encode)
    }

    func output() throws -> (values: [Float], tokens: Int) {
        precondition(result != nil)
        return try result!.get()
    }
}

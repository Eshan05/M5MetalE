import Foundation

/// One utterance's streaming LiquidCodec state. Six 320-sample hops per
/// generated frame. Only emit samples whose overlap is complete.
final class SpeechCodec {
    let weights: SpeechWeights
    private let stack: SpeechStack
    private let basis: [Float]
    private let window: [Float]
    private var tail = [Float](repeating: 0, count: 960)
    private var envelope = [Float](repeating: 0, count: 960)
    private var started = false

    init(_ weights: SpeechWeights, basis: [Float]) throws {
        self.basis = basis
        self.weights = weights
        self.stack = SpeechStack(weights, depth: false)
        window = try weights.load("codec.decoder.istft.window", [1280])
    }

    static func makeBasis(_ window: [Float]) -> [Float] {
        var result = [Float](repeating: 0, count: 1280*1282)
        let angles = (0..<1280).map { Double($0)*2*Double.pi/1280 }
        let real = angles.map { Float(cos($0)) }
        let imaginary = angles.map { -Float(sin($0)) }
        for j in 0..<1280 {
            for k in 0...640 {
                let i = (j*k)%1280
                let single = k == 0 || k == 640
                let scale = window[j] / (single ? 1280 : 640)
                result[j*1282+k] = scale * real[i]
                if !single { result[j*1282+641+k] = scale * imaginary[i] }
            }
        }
        return result
    }

    func push(_ codes: [Int]) throws -> [Float] {
        guard codes.count == 12, codes.allSatisfy({ (0..<2016).contains($0) }) else { throw SpeechError.invalidInput }
        var latent: [Float] = []
        for var code in codes {
            for radix in [8,7,6,6] {
                latent.append(Float(code % radix - radix/2) / Float(radix/2))
                code /= radix
            }
        }
        let projected = try weights.linear(latent, "codec.quantizer.project_out", 48, 256, bias: true)
        let vector = try weights.linear(projected, "codec.from_quantizer", 256, 512, bias: true)
        let x = try stack.run(Array(Array(repeating: vector, count: 6).joined()))
        var spec = try weights.linear(x, "codec.decoder.lin", 512, 1282, bias: true)
        for s in 0..<6 {
            for k in 0...640 {
                let i = s*1282+k, mag = expf(spec[i]), angle = spec[i+641]
                spec[i] = mag * cosf(angle)
                spec[i+641] = mag * sinf(angle)
            }
        }
        let frames = SpeechWeights.multiply(spec, basis, 1282, 1280)
        var samples = tail + [Float](repeating: 0, count: 1920)
        var gains = envelope + [Float](repeating: 0, count: 1920)
        for s in 0..<6 {
            for j in 0..<1280 {
                samples[s*320+j] += frames[s*1280+j]
                gains[s*320+j] += window[j]*window[j]
            }
        }
        tail = Array(samples.suffix(960))
        envelope = Array(gains.suffix(960))
        let first = started ? 0 : 480
        started = true
        return (first..<1920).map { samples[$0] / gains[$0] }
    }

    func finish() -> [Float] {
        guard started else { return [] }
        started = false
        return (0..<480).map { tail[$0] / envelope[$0] }
    }
}

/// English read-aloud for the local 12-codebook LFM3 Omni checkpoint.
/// Reuse one instance serially. The decoder and weights are shared between
/// calls, while generation, convolution and audio history are per utterance.
public final class LFM3Speech {
    public static let sampleRate = 24000
    private let basis: [Float]
    private let model: LFM3GPUModel
    private let weights: SpeechWeights
    private let depth: SpeechStack
    private let gpu: SpeechDepth?
    public enum DepthMode { case reference, tensorOps }
    private let prefix = "model.depth_decoder."

    public init(store: OllamaModel, ctx: MetalContext, depthMode: DepthMode = .reference) throws {
        weights = SpeechWeights(store)
        basis = try SpeechCodec.makeBasis(weights.load("codec.decoder.istft.window", [1280]))
        depth = SpeechStack(weights, depth: true)
        gpu = try depthMode == .tensorOps ? SpeechDepth(weights, ctx: ctx) : nil
        model = try LFM3GPUModel(leanFrom: store, ctx: ctx)
        guard model.config.hiddenSize == 2048 else { throw SpeechError.invalidInput }
    }

    private func table(_ k: Int) throws -> [Float] {
        try weights.load(prefix+"depth_embeddings.\(k).embedding.weight", [2017,1024])
    }

    private func frame<R: RandomNumberGenerator>(_ hidden: [Float], history: [[Int]], rng: inout R) throws -> [Int] {
        let slots = try gpu == nil ? weights.linear(hidden, prefix+"depth_linear", 2048, 12288, bias: true) : []
        let order = gpu?.order ?? (0..<12).shuffled(using: &rng)
        var codes = [Int](repeating: -1, count: 12)
        // Stamp each code with its codebook to penalize repeats exactly once.
        var visited = [Int8](repeating: -1, count: 2017)
        for base in [0,4,8] {
            let selected = order[base..<(base+4)]
            let predictions: [[Float]]
            if let gpu {
                predictions = try gpu.reveal(codes: codes, base: base)
            } else {
                let mask = try weights.load(prefix+"mask_embedding", [1024])
                var x = slots
                for k in 0..<12 {
                    let known = codes[k] >= 0
                    let v = try known ? table(k) : mask
                    let start = known ? codes[k]*1024 : 0
                    for j in 0..<1024 { x[k*1024+j] += v[start+j] }
                }
                let out = try depth.run(x)
                predictions = try selected.map { k in
                    let h = try weights.norm(Array(out[k*1024..<(k+1)*1024]),
                                             prefix+"depth_embeddings.\(k).embedding_norm", 1024)
                    return try SpeechWeights.multiply(h, table(k), 1024, 2017)
                }
            }
            for (index,k) in selected.enumerated() {
                var logits = predictions[index]
                for prior in history.suffix(64) {
                    let recent = prior[k]
                    if visited[recent] == Int8(k) { continue }
                    visited[recent] = Int8(k)
                    logits[recent] *= logits[recent] < 0 ? 1.2 : 1 / 1.2
                }
                let maxLogit = logits.max()!
                var total: Float = 0
                for j in logits.indices {
                    total += expf((logits[j] - maxLogit)/0.4)
                    logits[j] = total
                }
                guard total.isFinite, total > 0 else { throw SpeechError.nonFinite }
                let threshold = Float.random(in: 0..<total, using: &rng)
                codes[k] = logits.firstIndex(where: { $0 > threshold }) ?? 2016
            }
        }
        return codes
    }

    private func feedback(_ codes: [Int]) throws -> [Float] {
        if let gpu { return try gpu.feedback(codes) }
        let embeddings = try weights.load("model.codebook_embedding.weight", [12*2017,2048])
        var x = [Float](repeating: 0, count: 2048)
        for k in codes.indices {
            let start = (2017*k + codes[k])*2048
            for j in 0..<2048 { x[j] += embeddings[start+j] }
        }
        return x
    }

    /// Read an English passage with independent decoder histories, one RNG
    /// stream and a single output budget. Validation precedes the first sample.
    public func readEnglish<R: RandomNumberGenerator>(
        _ text: String, using tokenizer: SpeechPrompt, female: Bool = true,
        maxFrames: Int? = nil, rng: inout R, emit: ([Float]) throws -> Void
    ) throws {
        let full = try tokenizer.english(text, female: female)
        let groups = SpeechPrompt.groups(text)
        let prompts = groups.count == 1 ? [full] : try groups.map { try tokenizer.english($0, female: female) }
        var remaining = maxFrames ?? min(1600, 64 + full.count * 8)
        guard remaining > 0, remaining <= 4096 - full.count else { throw SpeechError.invalidInput }

        for (index, prompt) in prompts.enumerated() {
            guard remaining > 0 else { throw SpeechError.frameLimit }
            var samples = 0
            try generate(prompt: prompt, maxFrames: remaining, rng: &rng) { chunk in
                // Smooth only the inner edges of the 60 ms first block and
                // 20 ms codec tail. No silence or extra buffering at joins.
                var pcm = chunk
                let fade = Self.sampleRate / 200
                if index > 0 && samples == 0 {
                    for i in 0..<fade { pcm[i] *= Float(i) / Float(fade) }
                }
                if index + 1 < prompts.count && pcm.count == 480 {
                    for i in 0..<fade { pcm[pcm.count-1-i] *= Float(i) / Float(fade) }
                }
                try emit(pcm)
                samples += pcm.count
            }
            remaining -= samples / 1920
        }
    }

    /// Input includes the TTS system prompt, user text and assistant audio marker.
    public func generate<R: RandomNumberGenerator>(prompt: [Int], maxFrames: Int, rng: inout R,
                                                    emit: ([Float]) throws -> Void) throws {
        guard prompt.first == 124894, prompt.last == 125012, prompt.count <= 512,
              maxFrames > 0, maxFrames <= 4096 - prompt.count else { throw SpeechError.invalidInput }
        let codec = try SpeechCodec(weights, basis: basis)
        let session = try LFM3Session(engine: model, maxContext: prompt.count+maxFrames)
        gpu?.plan(using: &rng)
        var hidden = try model.speechHidden(prompt, session: session, depth: gpu)
        var history: [[Int]] = []
        for _ in 0..<maxFrames {
            let codes = try frame(hidden, history: history, rng: &rng)
            if codes.contains(2016) {
                guard !history.isEmpty else { throw SpeechError.emptyAudio }
                let tail = codec.finish()
                guard tail.allSatisfy(\.isFinite) else { throw SpeechError.nonFinite }
                try emit(tail)
                return
            }
            gpu?.plan(using: &rng)
            if gpu != nil && !history.isEmpty {
                // Once playback has started, compute the independent waveform
                // on the CPU during the next Metal backbone submission.
                var audio: [Float] = []
                hidden = try model.speechHidden([125032], session: session, feedback: feedback(codes), depth: gpu) {
                    audio = try codec.push(codes)
                }
                guard audio.allSatisfy(\.isFinite) else { throw SpeechError.nonFinite }
                try emit(audio)
            } else {
                let block = try codec.push(codes)
                guard block.allSatisfy(\.isFinite) else { throw SpeechError.nonFinite }
                try emit(block)
                hidden = try model.speechHidden([125032], session: session, feedback: feedback(codes), depth: gpu)
            }
            history.append(codes)
        }
        throw SpeechError.frameLimit
    }
}

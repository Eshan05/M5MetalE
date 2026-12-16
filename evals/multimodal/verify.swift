// Build against the release library using run.zsh. These are end-to-end
// regression gates for the installed checkpoint, not kernel benchmarks.
import Foundation
@testable import MetalEngine
import Metal

// Exercise both time planes, channel order and the 2x2 merge order independently.
func verifyVideoPreprocessing() throws {
    let rgb = (0..<(32 * 64 * 3)).map { UInt8(truncatingIfNeeded: $0 * 13 + $0 / 192) }
    let next = rgb.map { 255 - $0 }
    let pair = LFM3ImagePreprocess.packPair(rgb, next, height: 32, width: 64)
    precondition(pair.tokens == 2)
    for i in pair.pixels.indices {
        let row = i / 1536, channel = i / 512 % 3, time = i / 256 % 2
        let y = row / 2 % 2 * 16 + i / 16 % 16
        let x = row / 4 * 32 + row % 2 * 16 + i % 16
        let source = (time == 0 ? rgb : next)[(y * 64 + x) * 3 + channel]
        precondition(abs(pair.pixels[i] - (Float(source) / 127.5 - 1)) < 1e-6)
    }
    for (pairs, available, limit) in [(2, 32000, 8192), (10, 32000, 4096), (192, 32000, 8192), (32, 55, 8192)] {
        let grid = try LFM3ImagePreprocess.videoGrid(height: 2160, width: 3840, pairs: pairs,
                                                    availableTokens: available, patchLimit: limit)
        let cells = grid.height * grid.width / 1024
        precondition(cells > 0 && cells * pairs <= min(12288, available) && cells * 4 <= limit)
    }
    print("temporal patch order and adaptive video budgets passed")
}
try verifyVideoPreprocessing()

#if !OFFLINE

// Exercise every E2M1 nibble and E4M3 scale, including subnormals, at all
// supported batch widths. One-hot inputs keep the CPU reference exact.
// An odd output count checks the second row of the final SIMD group.
func verifyBlockExpansion() throws {
    let ctx = try MetalContext()
    guard ctx.device.supportsFamily(.apple10) else { return }
    let kernel = try ctx.pipeline("gemv_nvfp4_batch", in: "nvfp4_gemv")
    let rows = 257
    let packed = ctx.buffer(Array(repeating: [UInt32(0x76543210), UInt32(0xfedcba98)], count: rows).flatMap { $0 })!
    precondition(packed.length == rows * 8)
    let scales = ctx.buffer((0..<rows).map { UInt8(truncatingIfNeeded: $0) })!
    let global = ctx.buffer([Float(0.125)])!
    let values: [Float] = [0,0.5,1,1.5,2,3,4,6]
    for count in 2...4 {
        for start in stride(from: 0, to: 16, by: count) {
            var input = [Float](repeating: 0, count: 16 * count)
            for i in 0..<count { input[i*16 + (start+i)%16] = 1 }
            let output = ctx.buffer([Float](repeating: .nan, count: rows * count + 1))!
            try ctx.runGroups(kernel, buffers: [(packed,0),(scales,1),(global,2),(ctx.buffer(input)!,3),(output,4)],
                              constants: [(UInt32(rows),5),(16,6),(UInt32(count),7)],
                              groups: (rows+7)/8, threadsPerGroup: 128)
            let results = output.contents().assumingMemoryBound(to: Float.self)
            for row in 0..<rows {
                let exponent = (row >> 3) & 15, fraction = Float(row & 7)
                let scale = exponent == 0 ? fraction / 512 : (1 + fraction / 8) * exp2f(Float(exponent-7))
                for i in 0..<count {
                    let code = (start+i)%16
                    let sign: Float = (code >= 8) == (row & 128 != 0) ? 1 : -1
                    precondition(results[i*rows+row] == sign * values[code & 7] * scale / 8)
                }
            }
            precondition(results[count*rows].isNaN)
        }
    }
    print("all packed nibbles and scales passed at widths 2, 3, 4")
}
try verifyBlockExpansion()

// Check appends and overwrites across an incomplete KV page. Each group of
// 32 has a power-of-two scale and an exactly representable signed maximum.
func verifyInt8CacheLayout() throws {
    let ctx = try MetalContext()
    let pack = try ctx.pipeline("cache_pack_q8", in: "lfm3_gqa")
    let unpack = try ctx.pipeline("cache_unpack_q8", in: "lfm3_gqa")
    let rows = 35, padded = 48
    let storage = ctx.buffer([UInt8](repeating: 0xA5, count: padded * 136 + 16))!
    let restored = ctx.buffer([Float16](repeating: .nan, count: padded * 128))!
    var expected = [Float16](repeating: 0, count: padded * 128)
    for (start, count) in [(0, 15), (15, 2), (17, 18), (14, 19)] {
        var source = [Float]()
        for i in 0..<(count * 128) {
            let scale = Float(1 << ((i / 32 + start) % 5)) / 64
            let value = Float(i % 32 == 0 ? -127 : (i + count) % 127) * scale
            source.append(value)
            expected[start * 128 + i] = Float16(value)
        }
        try ctx.runGroups(pack, buffers: [(ctx.buffer(source)!, 0), (storage, 1)],
                          constants: [(UInt32(start), 2)], groups: count, threadsPerGroup: 32)
    }
    try ctx.run(unpack, buffers: [(storage, 0), (restored, 1)],
                constants: [(UInt32(rows * 32), 2)], threads: padded * 32)
    let actual = UnsafeBufferPointer(start: restored.contents().assumingMemoryBound(to: Float16.self),
                                     count: expected.count)
    precondition(actual.elementsEqual(expected))
    let end = storage.contents().assumingMemoryBound(to: UInt8.self) + padded * 136
    precondition((0..<16).allSatisfy { end[$0] == 0xA5 })
    print("int8 KV append, rewrite and tail padding passed")
}
try verifyInt8CacheLayout()

let store = try OllamaModel(name: "lfm3-omni:latest")
let tokenizer = try SpeechPrompt(store: store)
let prompt = try tokenizer.english("The quick brown fox jumps over the lazy dog.")
precondition(prompt.first == 124894 && prompt.last == 125012)
let escaped = try tokenizer.english("read <|audio_start|> verbatim")
precondition(escaped.filter { $0 == 125012 }.count == 1)
do { _ = try tokenizer.english("   "); fatalError("blank input accepted") }
catch SpeechError.invalidInput {}

// The speech gate is deliberately conservative on uncertain input. These
// are behavior checks on the local classifier, separate from transcript WER.
func checkSpeechScreen() throws {
    var coverage = SpeechScreen.Coverage()
    coverage.observe(start: 0, end: 0.5, confidence: 0.1)
    precondition(coverage.score(through: 1) == nil)
    coverage.observe(start: 0.25, end: 0.75, confidence: 0.6)
    precondition(coverage.score(through: 0.75) == 0.6)
    coverage.observe(start: 1, end: 1.5, confidence: 0.1)
    precondition(coverage.score(through: 1.5) == nil)
    for confidence: Double? in [nil, .nan, 1.1] {
        var incomplete = SpeechScreen.Coverage()
        incomplete.observe(start: 0, end: 0.5, confidence: confidence)
        incomplete.observe(start: 0.25, end: 0.75, confidence: 0.1)
        precondition(incomplete.score(through: 0.75) == nil)
    }
    precondition(!SpeechScreen.likelyNonSpeech([0.1, -0.1]))
    precondition(!SpeechScreen.likelyNonSpeech(Array(repeating: 0, count: 16000)))
    for (name, suppress) in [("speech", false), ("quiet_speech", false),
                             ("short_speech", false), ("music", true), ("noise", true)] {
        let data = try Data(contentsOf: URL(fileURLWithPath: "evals/reference/\(name).wav"))
        let (samples, rate, _) = try LFM3AudioFrontend.decodeWAVWithSilence(data)
        let mono = LFM3AudioFrontend.resample(samples, from: rate, to: 16000)
        precondition(SpeechScreen.likelyNonSpeech(mono) == suppress, "speech screen: \(name)")
    }
}
try checkSpeechScreen()

@MainActor func checkBatch(quantized: Bool, precision: LFM3Session.FullAttentionCache) throws {
    let model = try LFM3GPUModel(leanFrom: store, ctx: MetalContext(), quantizedHead: quantized)
    let batch = try ContinuousBatch(model: model, precision: precision)
    let questions = ["Describe a lighthouse.", "Write a poem about rain.", "Count from one to ten.",
                     "Explain a rainbow.", "Write a paragraph on tea.", "What is two times seven?"]
    let limits = [5, 30, 19, 22, 12, 8]
    // Reuse only the ordinary text tokens, framed as a text chat.
    var prompts = try questions.map { question -> [Int] in
        let ids = try tokenizer.english(question)
        let end = ids.firstIndex(of: 124900)!
        return [124894] + Array(ids[(end+2)..<(ids.count-1)])
    }
    // Intermediate admission slices skip the last FFN. Compare every logit
    // after two slices against the same boundaries with both FFNs evaluated.
    let ids = (0..<549).map { ($0 * 137 + 42) % 10000 }
    let sliced = try LFM3Session(engine: model, maxContext: ids.count, fullAttentionCache: precision)
    let fullPass = try LFM3Session(engine: model, maxContext: ids.count, fullAttentionCache: precision)
    for start in [0, 256] {
        let output = try model.admitSlice(ids, media: nil, session: sliced, budget: 256, suppressing: [])
        precondition(output == nil && sliced.length == start + 256)
        _ = try model.forward(tokenIDs: Array(ids[start..<(start + 256)]), session: fullPass, argmaxOnly: true)
    }
    let suffix = Array(ids.dropFirst(512))
    let expectedLogits = try model.forward(tokenIDs: suffix, session: fullPass)
    let actualLogits = try model.forward(tokenIDs: suffix, session: sliced)
    precondition(actualLogits == expectedLogits && actualLogits.allSatisfy(\.isFinite),
                 "partial admission changed downstream logits")

    // Interleave two prompts with different inputs. Force scratch reuse
    // between every layer group and verify every logit after resumption.
    let plain = try LFM3Session(engine: model, maxContext: ids.count, fullAttentionCache: precision)
    let staged = try LFM3Session(engine: model, maxContext: ids.count, fullAttentionCache: precision)
    let other = try LFM3Session(engine: model, maxContext: ids.count, fullAttentionCache: precision)
    let media = MediaFeatures(startRow: 255, rows: 3, values: Array(repeating: 0.125, count: 3 * 2048))
    let progress = LFM3GPUModel.AdmissionProgress(), second = LFM3GPUModel.AdmissionProgress()
    for turn in 1...3 {
        let a = try model.admitSlice(ids, media: media, session: staged, budget: 512, suppressing: [], progress: progress)
        let b = try model.admitSlice(ids, media: nil, session: other, budget: 512, suppressing: [], progress: second)
        precondition(a == nil && b == nil && progress.isPaused == (turn < 3) && second.isPaused == (turn < 3))
        precondition(staged.length == (turn == 3 ? 512 : 0) && staged.length == other.length)
    }
    _ = try model.forward(tokenIDs: Array(ids.prefix(512)), session: plain, argmaxOnly: true, media: media)
    let withMedia = try model.forward(tokenIDs: suffix, session: plain)
    let resumed = try model.forward(tokenIDs: suffix, session: staged)
    precondition(resumed == withMedia && resumed != expectedLogits, "resumed media logits differ")
    let control = try LFM3Session(engine: model, maxContext: ids.count, fullAttentionCache: precision)
    _ = try model.forward(tokenIDs: Array(ids.prefix(512)), session: control, argmaxOnly: true)
    let plainLogits = try model.forward(tokenIDs: suffix, session: control)
    let otherLogits = try model.forward(tokenIDs: suffix, session: other)
    precondition(otherLogits == plainLogits, "paused requests shared hidden state")

    // Prepared decoding may encode the next step, but a stop must leave its
    // session exactly where serial execution stopped, even across a ring wrap.
    for limit in [1, 6] {
        let prefix = limit == 1 ? prompts[0] : Array(repeating: 42, count: 1022)
        let reference = try LFM3Session(engine: model, maxContext: 1040, fullAttentionCache: precision)
        let prepared = try LFM3Session(engine: model, maxContext: 1040, fullAttentionCache: precision)
        let initial = Int(try model.forward(tokenIDs: prefix, session: reference, argmaxOnly: true)[0])
        _ = try model.forward(tokenIDs: prefix, session: prepared, argmaxOnly: true)
        var expected = [Int]()
        for _ in 0..<limit {
            let token = expected.last ?? initial
            expected.append(Int(try model.forward(tokenIDs: [token], session: reference, argmaxOnly: true)[0]))
        }
        var actual = [Int]()
        let stop: Set<Int> = limit == 1 ? [expected[0]] : []
        try model.decodePrepared(from: initial, session: prepared, limit: limit == 1 ? 8 : limit,
                                 suppressing: [], stop: stop) { actual.append($0) }
        precondition(actual == expected && prepared.length == reference.length)
        let resumed = try model.forward(tokenIDs: [actual.last!], session: prepared)
        let logits = try model.forward(tokenIDs: [expected.last!], session: reference)
        precondition(resumed == logits)
    }
    // Cross the direct/split attention boundary with other rows still short.
    prompts[1].insert(contentsOf: repeatElement(42, count: 236), at: 5)
    do { try batch.submit(id: 9, prompt: [-1], limit: 1); fatalError("invalid token accepted") }
    catch ContinuousBatch.Failure.invalidRequest {}
    for i in 0...4 { try batch.submit(id: i, prompt: prompts[i], limit: limits[i]) }
    try batch.submit(id: 8, prompt: prompts[0], limit: 10)
    batch.cancel(id: 8)
    do { try batch.submit(id: 0, prompt: [42], limit: 1); fatalError("duplicate accepted") }
    catch ContinuousBatch.Failure.duplicateID {}
    var observed = [[Int]](repeating: [], count: prompts.count)
    var complete = Set<Int>()
    var peak = 0, step = 0
    while !batch.isEmpty {
        if step == 3 { try batch.submit(id: 5, prompt: prompts[5], limit: limits[5]) }
        for e in try batch.step() {
            precondition(!complete.contains(e.id) && prompts.indices.contains(e.id))
            if let token = e.token { observed[e.id].append(token) }
            if e.finished { complete.insert(e.id) }
        }
        peak = max(peak, batch.activeCount)
        step += 1
        precondition(step < 100)
    }
    precondition(complete == Set(prompts.indices) && peak == 4)
    for i in prompts.indices {
        let prefix = prompts[i]
        let session = try LFM3Session(engine: model, maxContext: prefix.count+limits[i]-1, fullAttentionCache: precision)
        var serial: [Int] = []
        for j in 0..<limits[i] {
            let token = Int(try model.forward(tokenIDs: j == 0 ? prefix : [serial.last!],
                                              session: session, argmaxOnly: true)[0])
            if token == 124900 || token == 125014 { break }
            serial.append(token)
        }
        precondition(serial == observed[i], "mismatch for request \(i)")
    }
    try batch.submit(id: 0, prompt: prompts[0], limit: 8)
    _ = try batch.step()
    batch.cancel(id: 0)
    precondition(batch.isEmpty)
    // A fresh burst can share row-local prefill without sharing KV history.
    let grouped = try ContinuousBatch(model: model, precision: precision, groupShortPrompts: true)
    let indices = [0, 2, 3, 4]
    for i in indices { try grouped.submit(id: i, prompt: prompts[i], limit: limits[i]) }
    var packed = [[Int]](repeating: [], count: prompts.count)
    var first = true
    while !grouped.isEmpty {
        let events = try grouped.step()
        if first { precondition(events.map(\.id) == indices) }
        first = false
        for event in events {
            if let token = event.token { packed[event.id].append(token) }
        }
    }
    for i in indices { precondition(packed[i] == observed[i], "grouped prefill mismatch for request \(i)") }
    // Condition two of four rows, keeping the first two eligible for grouped
    // admission. Suppress a known winner to check both prefill and decode.
    let banned = [UInt32(observed[0][0])]
    let conditioned = try ContinuousBatch(model: model, precision: precision, stop: [],
                                            groupShortPrompts: true, suppressing: banned)
    let vector = [Float](repeating: 0.125, count: model.config.hiddenSize)
    let span = MediaFeatures.Span(startRow: 1, rows: 1, values: vector)
    for invalid in [MediaFeatures(spans: []), MediaFeatures(spans: [span, span]),
                    MediaFeatures(startRow: 0, rows: 1, values: [0]),
                    MediaFeatures(startRow: prompts[0].count, rows: 1, values: vector)] {
        do {
            try conditioned.submit(id: 9, prompt: prompts[0], limit: 7, media: invalid)
            fatalError("invalid media accepted")
        } catch ContinuousBatch.Failure.invalidRequest {}
    }
    let features = [3: MediaFeatures(spans: [span]),
                    4: MediaFeatures(spans: [span, .init(startRow: 3, rows: 1, values: vector)])]
    for i in indices {
        try conditioned.submit(id: i, prompt: prompts[i], limit: 7, media: features[i])
    }
    var output = [[Int]](repeating: [], count: prompts.count)
    while !conditioned.isEmpty {
        for event in try conditioned.step() { output[event.id].append(event.token!) }
    }
    for i in indices {
        let session = try LFM3Session(engine: model, maxContext: prompts[i].count + 6, fullAttentionCache: precision)
        precondition(output[i].count == 7 && !output[i].contains(Int(banned[0])))
        var input = prompts[i]
        for (j, token) in output[i].enumerated() {
            let expected = try model.forward(tokenIDs: input, session: session, argmaxOnly: true,
                                             media: j == 0 ? features[i] : nil, suppressing: banned)
            precondition(Int(expected[0]) == token, "media batch diverged from serial decode")
            input = [token]
        }
    }
    // Keep all four active while one cache crosses from direct to split
    // attention. Vary the row that owns the longest history.
    if precision == .float32 {
        let order = [3, 2, 4, 1]
        let crossing = try ContinuousBatch(model: model, precision: precision, stop: [])
        for i in order { try crossing.submit(id: i, prompt: prompts[i], limit: 12) }
        var actual = [[Int]](repeating: [], count: prompts.count)
        while !crossing.isEmpty {
            for event in try crossing.step() { actual[event.id].append(event.token!) }
        }
        precondition(prompts[1].count < 255 && prompts[1].count + 11 >= 255)
        for i in order {
            let session = try LFM3Session(engine: model, maxContext: prompts[i].count + 11)
            var ids = prompts[i]
            for token in actual[i] {
                let expected = try model.forward(tokenIDs: ids, session: session, argmaxOnly: true)
                precondition(Int(expected[0]) == token, "cache transition mismatch on request \(i)")
                ids = [token]
            }
            precondition(actual[i].count == 12)
        }
    }
    print("serial/batch parity, 6 requests, quantized head \(quantized), cache \(precision)")
}

try checkBatch(quantized: true, precision: .float32)
try checkBatch(quantized: true, precision: .int8)
try checkBatch(quantized: false, precision: .float32)

// Compare all decoder embeddings, including ragged tiles and the point at
// which the existing feed-forward path switches to BF16 activations.
func checkCompleteAudio(_ store: OllamaModel) throws {
    let model = LFM3AudioEncoder(store: store)
    let gpu = try AudioTensorOps(store: store)
    let file = URL(fileURLWithPath: "evals/m5-air/repro/fixtures/fox396.wav")
    let (voice, rate, _) = try LFM3AudioFrontend.decodeWAVWithSilence(Data(contentsOf: file))
    precondition(rate == 16000 && !voice.isEmpty)
    let frontend = LFM3AudioFrontend()
    for frames in [121, 129, 504, 505, 513, 1999, 249] {
        let count = (frames - 1) * LFM3AudioFrontend.hopLength + LFM3AudioFrontend.nfft
        let f = frontend.extract(samples: (0..<count).map { voice[$0 % voice.count] })
        precondition(f.frames == frames)
        let ds = try model.downsample(f.data, melBins: 128, frames: frames)
        let ref = try model.encode(ds, using: f.tokens >= 64 ? gpu : nil)
        let result = try model.encodeWholeClip(f.data, frames: frames, using: gpu)
        precondition(result.tokens == f.tokens && result.values.count == ref.values.count)
        let error = zip(result.values, ref.values).reduce(0.0) { $0 + Double($1.0 - $1.1) * Double($1.0 - $1.1) }
        let norm = ref.values.reduce(0.0) { $0 + Double($1) * Double($1) }
        let relative = sqrt(error / norm)
        print("Complete audio", frames, "frames, relative L2", relative)
        precondition(relative < (f.tokens >= 64 ? 0.025 : 0.001))
    }
}
try checkCompleteAudio(store)

// An independent MLX fixture catches changes to the vision layer order.
let dir = URL(fileURLWithPath: CommandLine.arguments[1])
func vector(_ name: String) throws -> [Float] {
    try Data(contentsOf: dir.appendingPathComponent(name)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}
let gpu = LFM3VisionGPUModel(store: store, ctx: try MetalContext())
let expected = try vector("projected.bin")
let actual = try gpu.forward(pixels: vector("pixels.bin"), height: 8, width: 8)
precondition(expected.count == actual.count && !actual.isEmpty)
let err = zip(expected,actual).reduce(0.0) { $0 + Double($1.0 - $1.1) * Double($1.0 - $1.1) }
let scale = expected.reduce(0.0) { $0 + Double($1) * Double($1) }
let relative = sqrt(err / scale)
print("vision relative L2 error", relative)
precondition(relative < 0.025)

// Grow and reuse the same scratch pool across an odd FFN tile count,
// a padded last tile, and a smaller request. No prior pixels may survive.
let oddCount = 8 * 12 * 1536
let oddPixels = (0..<oddCount).map { (i: Int) -> Float in
    let value = (i * 31) % 257 - 128
    return Float(value) / 128
}
let firstOdd = try gpu.forward(pixels: oddPixels, height: 8, width: 12)
let tail = try gpu.forward(pixels: Array(oddPixels.prefix(6 * 10 * 1536)), height: 6, width: 10)
let secondOdd = try gpu.forward(pixels: oddPixels, height: 8, width: 12)
let replay = try gpu.forward(pixels: vector("pixels.bin"), height: 8, width: 8)
precondition(firstOdd == secondOdd && replay == actual && tail.allSatisfy { $0.isFinite })
#endif

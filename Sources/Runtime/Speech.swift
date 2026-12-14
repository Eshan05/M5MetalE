import Foundation
import MetalEngine

private struct Seeded: RandomNumberGenerator {
    var seed: UInt64
    mutating func next() -> UInt64 {
        seed &+= 0x9e3779b97f4a7c15
        var value = seed
        value = (value ^ (value >> 30)) &* 0xbf58476d1ce4e5b9
        value = (value ^ (value >> 27)) &* 0x94d049bb133111eb
        return value ^ (value >> 31)
    }
}

private func wav(_ samples: [Float]) -> Data {
    var data = Data()
    func label(_ s: String) { data.append(contentsOf: s.utf8) }
    func put<T: FixedWidthInteger>(_ x: T) { withUnsafeBytes(of: x.littleEndian) { data.append(contentsOf: $0) } }
    let bytes = UInt32(samples.count * 2)
    let rate = UInt32(LFM3Speech.sampleRate)
    label("RIFF"); put(bytes + 36); label("WAVEfmt "); put(UInt32(16))
    put(UInt16(1)); put(UInt16(1)); put(rate); put(rate*2); put(UInt16(2)); put(UInt16(16))
    label("data"); put(bytes)
    for value in samples { put(Int16((min(1,max(-1,value))*32767).rounded())) }
    return data
}

func speak(_ args: [String], female: Bool = true) throws {
    let grouped = args.count > 4 && args.last == "--sentence-groups"
    let count = args.count - (grouped ? 1 : 0)
    guard count == 4 || count == 5, let seed = UInt64(count == 5 ? args[4] : "42") else {
        throw SpeechError.invalidInput
    }
    let url = URL(fileURLWithPath: args[3])
    guard !FileManager.default.fileExists(atPath: url.path) else { throw CocoaError(.fileWriteFileExists) }
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let tokenizer = try SpeechPrompt(store: store)
    let continuous = grouped ? nil : try tokenizer.english(args[2], female: female)
    let mode: LFM3Speech.DepthMode = args[1] == "--speak-gpu" ? .tensorOps : .reference
    let engine = try LFM3Speech(store: store, ctx: MetalContext(), depthMode: mode)
    var rng = Seeded(seed: seed)
    var samples: [Float] = []
    let start = DispatchTime.now().uptimeNanoseconds
    var first: Double = 0
    func emit(_ chunk: [Float]) {
        if samples.isEmpty { first = Double(DispatchTime.now().uptimeNanoseconds-start)/1e6 }
        samples += chunk
    }
    if let ids = continuous {
        try engine.generate(prompt: ids, maxFrames: min(1600, 64 + ids.count * 8), rng: &rng, emit: emit)
    } else {
        try engine.readEnglish(args[2], using: tokenizer, female: female, rng: &rng, emit: emit)
    }
    let seconds = Double(DispatchTime.now().uptimeNanoseconds-start)/1e9
    let duration = Double(samples.count)/Double(LFM3Speech.sampleRate)
    try wav(samples).write(to: url, options: .withoutOverwriting)
    print(String(format: "first PCM %.1f ms, %.2f s speech, %.2fx real time", first, duration, duration/seconds))
}

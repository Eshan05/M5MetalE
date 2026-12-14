import CryptoKit
import Foundation

@testable import MetalEngine

typealias Front = LFM3AudioFrontend
let front = Front()
let encoder = LFM3AudioEncoder(store: try OllamaModel(name: "lfm3-omni:latest"))
func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func ms(_ t: UInt64) -> Double { Double(now() - t) / 1e6 }
let inputs = [
  "fox396", "negation", "noise", "silence", "music", "quiet", "gapped", "spoken-distractor",
  "spoken-amount", "ask-earth", "ask-count", "ask-code",
]
func load(_ name: String) throws -> [Float] {
  let file = URL(fileURLWithPath: "evals/m5-air/repro/fixtures/" + name + ".wav")
  let decoded = try Front.decodeWAV(Data(contentsOf: file))
  precondition(decoded.rate == 16000)
  return decoded.samples
}
let source = try load("fox396")
let oracle = Dictionary(
  uniqueKeysWithValues: try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8).split(
    separator: "\n"
  ).map { line in
    let words = line.split(separator: " ")
    return (String(words[0]), String(words[1]))
  })
precondition(inputs.allSatisfy { oracle[$0] != nil })
let timed = CommandLine.arguments.contains("--time")
print(
  "input,rate,tokens,known,chunk,pattern,round,offline_ms,stream_ms,tail_ms,drained_ms,early,max_abs,relative_l2,different,thermal"
)
@MainActor func test(_ name: String, _ pcm: [Float], _ rate: Int) throws {
  let baseline = Front.resample(pcm, from: rate, to: 16000)
  let f = front.extract(samples: baseline)
  func full() throws -> [Float] {
    let x = front.extract(samples: Front.resample(pcm, from: rate, to: 16000))
    let y = try encoder.forward(features: x.data, melBins: 128, frames: x.frames)
    precondition(y.tokens == f.tokens)
    return y.values
  }
  let ref = try full()
  if let expected = oracle[name] {
    let digest = ref.withUnsafeBytes { SHA256.hash(data: $0) }
    precondition(digest.map { String(format: "%02x", $0) }.joined() == expected)
  }
  for known in [false, true] {
    for chunk in (timed ? [16, 32] : [8, 16, 32]) {
      for round in (timed ? Array(-1..<8) : [-1]) {
        let pattern = timed ? [320] : [1, 159, 241, 17, 319, 1601, 3, 3907, 400, 11, 131]
        var control = 0.0
        func measureControl() throws {
          let t = now()
          let y = try full()
          control = ms(t)
          precondition(y == ref)
        }
        if round % 2 == 0 { try measureControl() }
        let stream = LFM3AudioEncoder.Stream(
          encoder, front, rate: rate, chunk: chunk, expectedTokens: known ? f.tokens : nil)
        var checked = 0
        if !timed {
          stream.checkpoint = { x in
            for m in 0..<128 {
              for i in 0..<x.frames {
                precondition(
                  x.data[m * x.frames + i].bitPattern
                    == f.data[m * f.frames + checked + i].bitPattern)
              }
            }
            checked += x.frames
          }
        }
        var offset = 0
        var i = 0
        var total = 0.0
        var ready = 0.0
        while offset < pcm.count {
          let stop = min(offset + pattern[i % pattern.count], pcm.count)
          let t = now()
          try stream.push(pcm[offset..<stop])
          let cost = ms(t)
          total += cost
          ready = max(ready, 1000 * Double(stop) / Double(rate)) + cost
          offset = stop
          i += 1
        }
        let early = stream.output.count / 2048
        let t = now()
        try stream.push([], end: true)
        let tail = ms(t)
        let drained = max(0, ready - 1000 * Double(pcm.count) / Double(rate)) + tail
        if round % 2 != 0 { try measureControl() }
        precondition(timed || checked == f.frames)
        precondition(stream.output.count == ref.count && stream.frames == f.frames)
        var diffs = 0
        var maxAbs = 0.0
        var squared = 0.0
        var norm = 0.0
        for j in ref.indices {
          let a = Double(stream.output[j])
          let b = Double(ref[j])
          precondition(a.isFinite && b.isFinite)
          if stream.output[j].bitPattern != ref[j].bitPattern { diffs += 1 }
          maxAbs = max(maxAbs, abs(a - b))
          squared += (a - b) * (a - b)
          norm += b * b
        }
        print(
          name, rate, f.tokens, known ? 1 : 0, chunk, timed ? "20ms" : "uneven", round, control,
          total + tail, tail, drained, early, maxAbs, sqrt(squared / max(norm, 1e-30)), diffs,
          ProcessInfo.processInfo.thermalState.rawValue, separator: ",")
      }
    }
  }
}
if !timed {
  for count in [
    1, 399, 400, 401, 1519, 1520, 1521, 10480, 10481, 20720, 20721, 41200, 41201, 80880, 80881,
  ] {
    try test("edge-\(count)", Array((source + source).prefix(count)), 16000)
  }
  for rate in [8000, 22050, 44100, 48000] {
    try test("resample-\(rate)", Front.resample(source, from: 16000, to: rate), rate)
  }
}
for name in (timed ? ["fox396", "gapped"] : inputs) { try test(name, try load(name), 16000) }
try test("long", Array(repeating: source, count: 4).flatMap { $0 }, 16000)

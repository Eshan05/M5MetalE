import CryptoKit
import Foundation

@testable import MetalEngine

// Independently hash the production, unpatched encoder's output.
let front = LFM3AudioFrontend()
let encoder = LFM3AudioEncoder(store: try OllamaModel(name: "lfm3-omni:latest"))
for path in CommandLine.arguments.dropFirst().sorted() {
  let file = URL(fileURLWithPath: path)
  let pcm = try LFM3AudioFrontend.decodeWAV(Data(contentsOf: file))
  let samples = LFM3AudioFrontend.resample(pcm.samples, from: pcm.rate, to: 16000)
  let f = front.extract(samples: samples)
  let y = try encoder.forward(features: f.data, melBins: 128, frames: f.frames)
  let hash = y.values.withUnsafeBytes { SHA256.hash(data: $0) }
  print(
    file.deletingPathExtension().lastPathComponent, hash.map { String(format: "%02x", $0) }.joined()
  )
}

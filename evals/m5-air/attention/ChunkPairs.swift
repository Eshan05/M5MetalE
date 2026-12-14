// Alternate independent release builds after every prompt chunk. Each process
// loads weights once and emits only timings and a digest of the last row.
import CryptoKit
import Foundation
import MetalEngine

let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"),
                             ctx: MetalContext(), quantizedHead: true)
var session: LFM3Session?
while let line = readLine() {
    try autoreleasepool {
        let ids = try JSONDecoder().decode([Int].self, from: Data(line.utf8))
        if ids.isEmpty {
            session = try LFM3Session(engine: model, maxContext: 32768, fullAttentionCache: .int8)
            print("ready")
        } else {
            let start = DispatchTime.now().uptimeNanoseconds
            let logits = try model.forward(tokenIDs: ids, session: session!)
            let ms = Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-6
            precondition(logits.count == model.config.vocabSize && logits.allSatisfy(\.isFinite))
            let hash = logits.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
            print(session!.length, ms, model.lastGPUSeconds * 1000, hash)
        }
        fflush(stdout)
    }
}

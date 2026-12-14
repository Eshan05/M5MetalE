import Foundation
import CryptoKit
import MetalEngine

struct Fixture: Decodable {
    let name: String
    let prefix, nextTurn: [Int]
}
let inputs = try JSONDecoder().decode([Fixture].self, from: FileHandle.standardInput.readDataToEndOfFile())
let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: MetalContext(), quantizedHead: true)

func hash(_ logits: [Float]) -> String {
    precondition(logits.count == 128000 && logits.allSatisfy(\.isFinite))
    return logits.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
}

@MainActor func pair(_ index: Int, _ length: Int, _ round: Int, reverse: Bool) throws {
    let f = inputs[index]
    let ids = Array(f.prefix.prefix(length))
    var hashes: [String]?
    for arm in reverse ? [1, 0] : [0, 1] {
        try autoreleasepool {
            let session = try LFM3Session(engine: model, maxContext: 32768, fullAttentionCache: .int8)
            model.testFinalTile = arm == 1
            let start = DispatchTime.now().uptimeNanoseconds
            let logits = try model.forward(tokenIDs: ids, session: session)
            let wall = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            let gpu = model.lastGPUSeconds * 1000
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            let step = try model.forward(tokenIDs: [f.prefix[length]], session: session)
            let follow = try model.forward(tokenIDs: f.nextTurn, session: session)
            precondition(session.length == length + 1 + f.nextTurn.count)
            let actual = [hash(logits), hash(step), hash(follow)]
            print("\(f.name),\(length),\(round),\(arm),\(wall),\(gpu),\(thermal)," + actual.joined(separator: ","))
            fflush(stdout)
            if let hashes { precondition(actual == hashes, "Logit mismatch: \(f.name) at \(length)") }
            hashes = actual
        }
    }
}
print("fixture,tokens,round,arm,wall_ms,gpu_ms,thermal,last,step,follow")
try pair(0, 1024, -1, reverse: false)
for n in [31, 32, 33, 96, 97, 511, 512, 513, 543, 544, 545, 1001] {
    try pair(4, n, -2, reverse: n.isMultiple(of: 2))
}
for n in [4096, 32640] {
    let cases = n == 4096 ? [3, 4, 5, 6] : [3, 5]
    for r in 0..<2 {
        for (j, index) in cases.enumerated() {
            try pair(index, n, r, reverse: (j + r) % 2 == 1)
        }
    }
}

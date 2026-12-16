// Diagnostic library only. Capture complete vocabulary logits at identical histories.
// Never interpret teacher-forced timing as the speed of a free-running CLI.
import Foundation
@testable import MetalEngine

struct Replay: Decodable {
    let prompt: [Int]
    let forced: [Int]
}

let store = try OllamaModel(name: "lfm3-omni:latest")
let tokens = try OmniTokenizer(store: store)
if CommandLine.arguments[1] == "ids" {
    while let line = readLine() {
        // Consume the launcher's actual sequence of string and control pieces.
        let pieces = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [Any]
        var ids = [124894]
        for piece in pieces {
            if let id = piece as? Int { ids.append(id) }
            else if let text = piece as? String { ids += tokens.encode(text) }
            else { preconditionFailure("Invalid template piece") }
        }
        print(String(decoding: try JSONEncoder().encode(ids), as: UTF8.self))
    }
} else {
    let test = try JSONDecoder().decode(Replay.self, from: FileHandle.standardInput.readDataToEndOfFile())
    let ctx = try MetalContext()
    let model = try LFM3GPUModel(leanFrom: store, ctx: ctx, quantizedHead: true)
    let banned: [UInt32] = [124899, 125012, 125015, 125032]
    let blocked = Set(banned.map { Int($0) })
    let url = URL(fileURLWithPath: CommandLine.arguments[2])
    guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
        throw CocoaError(.fileWriteUnknown)
    }
    let stream = try FileHandle(forWritingTo: url)
    defer { try? stream.close() }
    var reference: [Int] = []
    for round in 0...1 {
        let session = try LFM3Session(engine: model, maxContext: 32768, fullAttentionCache: .int8)
        var output: [Int] = []
        var gpu = 0.0
        _ = try model.forward(tokenIDs: Array(test.prompt.dropLast()), session: session,
                              argmaxOnly: true, suppressing: banned)
        var input = test.prompt.last!
        for expected in test.forced {
            let logits = try model.forward(tokenIDs: [input], session: session)
            gpu += model.lastGPUSeconds
            precondition(!logits.isEmpty && logits.allSatisfy { $0.isFinite })
            let best = logits.indices.lazy.filter { !blocked.contains($0) }.max { logits[$0] < logits[$1] }!
            if round == 1 {
                try logits.withUnsafeBytes { raw in try stream.write(contentsOf: Data(raw)) }
            }
            output.append(best)
            input = expected
        }
        if round == 0 { reference = output }
        precondition(output == reference && session.length == test.prompt.count + test.forced.count - 1)
        if round == 1 {
            let result: [String: Any] = ["predictions": output, "gpuSeconds": gpu]
            print(String(decoding: try JSONSerialization.data(withJSONObject: result), as: UTF8.self))
        }
    }
}

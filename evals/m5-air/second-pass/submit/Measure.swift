import Foundation
import CryptoKit
import Metal
@testable import MetalEngine

struct Prompt: Decodable {
    let name: String
    let prefix, nextTurn: [Int]
}

func digest<T>(_ items: [T]) -> String {
    items.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
}

let context = try MetalContext()
let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"),
                             ctx: context, quantizedHead: true)
let suppress: [UInt32] = [124899, 125012, 125015, 125032]
let fixtures = try JSONDecoder().decode([Prompt].self, from: FileHandle.standardInput.readDataToEndOfFile())
let quick = CommandLine.arguments.contains("--quick")
let count = quick ? 8 : 64

@MainActor func compare(_ prompt: Prompt, _ length: Int, _ reverse: Bool) throws {
    let session = try LFM3Session(engine: model, maxContext: 32768, fullAttentionCache: .int8)
    let inputs = (prompt.prefix + prompt.nextTurn).suffix(length)
    precondition(inputs.count == length)
    _ = try model.forward(tokenIDs: Array(inputs.dropLast()), session: session,
                          argmaxOnly: true, suppressing: suppress)
    // Full KV is append-only. Restore all state that can be overwritten in place.
    var mutable = session.convHistory.compactMap { $0 }
    for (i, layer) in model.layers.enumerated() where layer.type == "sliding_attention" {
        mutable += [session.kCache[i]!, session.vCache[i]!]
    }
    let saved = mutable.map { ($0, Data(bytes: $0.contents(), count: $0.length)) }
    let native = try SubmissionQueue(context.device)
    var reference: (String, String)?
    let orders = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1], [2, 0, 1], [1, 0, 2]]
    for round in -1..<(quick ? 2 : orders.count) {
        let index = round < 0 ? 0 : (reverse ? orders.count - 1 - round : round)
        for arm in orders[index] {
            try autoreleasepool {
                for (buffer, bytes) in saved {
                    bytes.copyBytes(to: buffer.contents().assumingMemoryBound(to: UInt8.self), count: bytes.count)
                }
                session.position = length - 1
                context.cpuEncodeNS = 0
                context.submitNS = 0
                context.gpuTimes.removeAll(keepingCapacity: true)
                context.useCallback = arm == 2
                context.native = arm == 1 ? native : nil
                var ids: [UInt32] = []
                var ticks: [UInt64] = []
                let thermal = ProcessInfo.processInfo.thermalState.rawValue
                let start = DispatchTime.now().uptimeNanoseconds
                try model.decodePrepared(from: inputs.last!, session: session, limit: count,
                                         suppressing: suppress, stop: []) { id in
                    ticks.append(DispatchTime.now().uptimeNanoseconds)
                    ids.append(UInt32(id))
                }
                let elapsed = DispatchTime.now().uptimeNanoseconds - start
                context.native = nil
                let times = context.gpuTimes
                precondition(ids.count == count && times.count == count && session.length == length - 1 + count)
                precondition(times.allSatisfy { $0.0 > 0 && $0.1 > $0.0 })
                let gpu = times.reduce(0.0) { $0 + $1.1 - $1.0 }
                let gaps = zip(times, times.dropFirst()).map { $1.0 - $0.1 }
                precondition(gaps.allSatisfy { $0 >= 0 })
                let gap = gaps.reduce(0, +) * 1e6 / Double(count - 1)
                let deltas = zip(ticks, ticks.dropFirst()).map { Double($1 - $0) / 1e6 }.sorted()
                let p95 = deltas[Int(ceil(Double(deltas.count) * 0.95)) - 1]
                let encode = Double(context.cpuEncodeNS) / 1000 / Double(count)
                let submit = Double(context.submitNS) / 1000 / Double(count)
                let wall = Double(elapsed) / 1000 / Double(count)
                let follow = try model.forward(tokenIDs: [Int(ids.last!)], session: session)
                precondition(follow.count == 128000 && follow.allSatisfy(\.isFinite))
                let hashes = (digest(ids), digest(follow))
                if let reference { precondition(reference == hashes, "Different tokens or resume logits") }
                reference = hashes
                print("\(prompt.name),\(length),\(round),\(arm),\(thermal),\(encode),\(submit),\(gpu*1e6/Double(count)),\(gap),\(wall),\(p95),\(hashes.0),\(hashes.1)")
                fflush(stdout)
            }
        }
    }
}

print("fixture,tokens,round,arm,thermal,encode_us,submit_us,gpu_us,gap_us,wall_us,p95_ms,ids,resume")
if quick {
    try compare(fixtures[1], 512, false)
} else {
    for (index, n) in [(1, 4096), (2, 32640), (1, 32640), (2, 4096)] {
        try compare(fixtures[index], n, index == 1)
    }
}

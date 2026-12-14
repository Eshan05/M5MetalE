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
    // Balanced first-order carryover, repeated with reversed sequence order.
    let block = [[0,1,3,2], [1,2,0,3], [2,3,1,0], [3,0,2,1]]
    let orders = block + block.reversed()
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
                context.native = arm % 2 == 1 ? native : nil
                var ids: [UInt32] = []
                var ticks: [UInt64] = []
                let thermal = ProcessInfo.processInfo.thermalState.rawValue
                let decode = arm < 2 ? model.decodePrepared : model.decodeResident
                let start = DispatchTime.now().uptimeNanoseconds
                try decode(inputs.last!, session, count, suppress, []) { id in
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
                // Command timestamps can overlap while a queue barrier waits.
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

enum Cancel: Error { case requested }

@MainActor func boundaries(_ prompt: Prompt, _ length: Int) throws {
    let session = try LFM3Session(engine: model, maxContext: length + 8, fullAttentionCache: .int8)
    let inputs = (prompt.prefix + prompt.nextTurn).suffix(length)
    _ = try model.forward(tokenIDs: Array(inputs.dropLast()), session: session,
                          argmaxOnly: true, suppressing: suppress)
    let origin = length - 1
    var mutable = session.convHistory.compactMap { $0 }
    for (i, layer) in model.layers.enumerated() where layer.type == "sliding_attention" {
        mutable += [session.kCache[i]!, session.vCache[i]!]
    }
    let saved = mutable.map { Data(bytes: $0.contents(), count: $0.length) }
    let history = session.convHistory
    let native = try SubmissionQueue(context.device)
    var baseline: [Int] = []
    try model.decodePrepared(from: inputs.last!, session: session, limit: 9,
                             suppressing: suppress, stop: []) { baseline.append($0) }
    let unique = baseline.indices.dropLast().last { $0 > 0 && !baseline.prefix($0).contains(baseline[$0]) }!
    for (test, n) in [("empty",0), ("one",1), ("stop",1), ("stop",unique+1),
                      ("cancel",1), ("cancel",2), ("cancel",5), ("cancel",9), ("limit",9)] {
        var ref: String?
        for arm in 0..<4 {
            session.convHistory = history
            for (b, bytes) in zip(mutable, saved) {
                bytes.copyBytes(to: b.contents().assumingMemoryBound(to: UInt8.self), count: b.length)
            }
            session.position = origin
            let limit = test == "stop" || test == "cancel" ? 9 : n
            let stop: Set<Int> = test == "stop" ? [baseline[n-1]] : []
            let decode = arm < 2 ? model.decodePrepared : model.decodeResident
            context.native = arm % 2 == 1 ? native : nil
            var ids: [Int] = []
            var cancelled = false
            var signalled: UInt64 = 0
            do {
                try decode(inputs.last!, session, limit, suppress, stop) { id in
                    ids.append(id)
                    precondition(session.length == origin + ids.count)
                    if ids.count == n {
                        signalled = DispatchTime.now().uptimeNanoseconds
                        if test == "cancel" { throw Cancel.requested }
                    }
                }
            } catch Cancel.requested { cancelled = true }
            let lag = signalled == 0 ? 0 : DispatchTime.now().uptimeNanoseconds - signalled
            context.native = nil
            precondition(cancelled == (test == "cancel") && ids == Array(baseline.prefix(n)))
            precondition(session.length == origin+n && session.nextHistory == nil)
            // At capacity, compare the accepted convolution state directly.
            // Otherwise force a different token over any discarded KV write.
            let hash: String
            if n == 9 {
                hash = digest(session.convHistory.compactMap { $0 }.flatMap {
                    Array(Data(bytes: $0.contents(), count: $0.length))
                })
            } else {
                let logits = try model.forward(tokenIDs: [(baseline[n] + 1) % 128000], session: session)
                precondition(logits.count == 128000 && logits.allSatisfy(\.isFinite))
                hash = digest(logits)
            }
            if let ref { precondition(ref == hash, "Changed resumed state") }
            ref = hash
            print("\(length),\(test),\(n),\(arm),\(Double(lag)/1e6),\(hash)")
        }
    }
}

if CommandLine.arguments.contains("--boundaries") {
    print("tokens,test,accepted,arm,return_ms,state")
    for length in [255, 2048, 32640] { try boundaries(fixtures[1], length) }
    exit(0)
}

print("fixture,tokens,round,arm,thermal,encode_us,submit_us,gpu_us,gap_us,wall_us,p95_ms,ids,resume")
if quick {
    try compare(fixtures[1], 512, false)
} else {
    for (index, n) in [(1, 4096), (2, 32640), (1, 32640), (2, 4096)] {
        try compare(fixtures[index], n, index == 1)
    }
}

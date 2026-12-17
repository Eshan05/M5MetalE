// Compare the LFM3 prefill shortcut to the complete per-operation path.
// Use the same GPU normalization and head for both. This is a correctness
// probe only: per-operation profiling introduces synchronization.
import Foundation
import Metal
@testable import MetalEngine

let ctx = try MetalContext()
precondition(ctx.device.supportsFamily(.apple10))
let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"),
                             ctx: ctx, quantizedHead: true)
let cfg = model.config
precondition(cfg.layerTypes.suffix(2) == ["full_attention", "conv"] && cfg.convLCache == 7)
let lastAttention = cfg.numLayers - 2

// A partial INT8 page contains unused bytes between the valid vectors and
// their scales. Never compare those bytes when a session is reused.
@MainActor func liveState(_ session: LFM3Session) -> Data {
    let history = session.convHistory[lastAttention + 1]!
    var result = Data(bytes: history.contents(), count: history.length)
    let rows = session.length * cfg.numKVHeads
    let pages = rows / 16, tail = rows % 16
    let offset = Int8KV.byteCount(heads: pages * 16)
    for buffer in [session.kCache[lastAttention]!, session.vCache[lastAttention]!] {
        result.append(Data(bytes: buffer.contents(), count: offset + tail * 128))
        if tail > 0 {
            result.append(Data(bytes: buffer.contents() + offset + 16 * 128, count: tail * 8))
        }
    }
    return result
}

func bytes(_ values: [Float]) -> Data {
    precondition(!values.isEmpty && values.allSatisfy { $0.isFinite })
    return values.withUnsafeBytes { Data($0) }
}

enum Path: CaseIterable { case reference, forward, admission }

let lengths = [95, 96, 97, 127, 128, 257, 511, 512, 513, 518, 519, 1025, 4097]
for n in lengths {
    let ids = (0..<n).map { ($0 * 7919 + n) % 32000 }
    let media = n > 512 ? MediaFeatures(startRow: 509, rows: min(n - 509, 12),
        values: (0..<(min(n - 509, 12) * cfg.hiddenSize)).map { Float($0 % 43) / 43 }) : nil
    var expected = [Data]()
    var promptLogits = Data()
    for mode in Path.allCases {
        let session = try LFM3Session(engine: model, maxContext: 8192, fullAttentionCache: .int8)
        if mode == .reference { setenv("METAL_PER_OP", "1", 1) } else { unsetenv("METAL_PER_OP") }
        let first: [Float]
        if mode == .admission {
            let progress = LFM3GPUModel.AdmissionProgress()
            var id: Int?
            var steps = 0
            repeat {
                steps += 1
                precondition(steps <= ((n + 511) / 512) * 3, "Admission stopped advancing")
                let position = session.length
                id = try model.admitSlice(ids, media: media, session: session, budget: 512,
                                          suppressing: [], progress: progress)
                if progress.isPaused { precondition(session.length == position) }
            } while id == nil
            first = [Float(id!)]
        } else {
            first = try model.forward(tokenIDs: ids, session: session, media: media)
            precondition(model.opLog.isEmpty == (mode != .reference))
        }
        precondition(session.length == n)
        var record = [liveState(session)]
        // Admission returns a greedy token. Compare the full logits for
        // ordinary forwards, then force the same next inputs on all paths.
        let best = mode == .admission ? first[0] : Float(first.indices.max { first[$0] < first[$1] }!)
        record.append(bytes([best]))
        if mode == .reference { promptLogits = bytes(first) }
        if mode == .forward { precondition(bytes(first) == promptLogits, "Prompt logits at \(n) rows") }
        let next = try model.forward(tokenIDs: [682], session: session)
        let follow = try model.forward(tokenIDs: Array(ids.prefix(97)), session: session)
        record += [bytes(next), bytes(follow), liveState(session)]
        if mode == .reference { expected = record }
        precondition(record == expected, "Prefill mismatch for \(n) rows, mode \(mode)")
    }
}
print("LFM3 prefill, resumed admission and continuation matched for \(lengths.count) lengths")

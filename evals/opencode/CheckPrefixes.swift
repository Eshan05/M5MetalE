// Compare the entire next-token distribution, including non-winning logits.
// Chunk sizes are identical in both arms to isolate cache state from arithmetic.
import Foundation
import MetalEngine

let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"),
                             ctx: MetalContext(), quantizedHead: true)
let cache = try LFM3PrefixCache(model: model, budget: 64 << 20)
let overwrite = Array(repeating: 1287, count: 1024)
let sizes = [1, 3, 4, 5, 511, 512, 513, 1023, 1024, 1025, 1117, 2049]

@MainActor func checkLogits(_ actual: [Float], prefix: [Int], suffix: [Int], label: String) throws {
    let fresh = try LFM3Session(engine: model, maxContext: LFM3Session.supportedContext,
                                fullAttentionCache: .int8)
    _ = try model.forward(tokenIDs: prefix, session: fresh, argmaxOnly: true)
    let expected = try model.forward(tokenIDs: suffix, session: fresh)
    precondition(actual.count > 100_000 && actual.map(\.bitPattern) == expected.map(\.bitPattern),
                 "Logit mismatch at \(label)")
    print("Matched \(actual.count) logits at \(label)")
}

for n in sizes {
    try autoreleasepool {
        let prefix = (0..<n).map { 100 + (n + 13 * $0) % 23000 }
        let suffix = Array(repeating: 478, count: n.isMultiple(of: 2) ? 33 : 1)
        let prompt = prefix + suffix

        let initial = cache.begin(prefix, limit: 1)
        precondition(initial.length == 0)
        _ = try model.forward(tokenIDs: prefix, session: initial, argmaxOnly: true)
        cache.finish(prefix, cancelled: false)

        // Occupy every sliding slot with unrelated data, then cancel.
        let other = cache.begin(overwrite, limit: 1)
        precondition(other.length == 0)
        _ = try model.forward(tokenIDs: overwrite, session: other, argmaxOnly: true)
        cache.finish(overwrite, cancelled: true)
        precondition(cache.begin(overwrite + suffix, limit: 1).length == 0)

        let resumed = cache.begin(prompt, limit: 1)
        precondition(resumed.length == n)
        let actual = try model.forward(tokenIDs: suffix, session: resumed)
        cache.finish(prompt, cancelled: false)

        try checkLogits(actual, prefix: prefix, suffix: suffix, label: "\(n) tokens")
    }
}

// A short prompt can generate far enough to overwrite several borrowed blocks.
// Restoring A then B also writes rows outside each new suffix.
try autoreleasepool {
    let pool = try LFM3PrefixCache(model: model, budget: 64 << 20)
    let a = (0..<1741).map { 502 + $0 % 101 }
    let b = (0..<733).map { 221 + $0 % 127 }
    let c = Array(repeating: 149, count: 97)
    for ids in [a, b] {
        let session = pool.begin(ids, limit: 1)
        precondition(session.length == 0)
        _ = try model.forward(tokenIDs: ids, session: session, argmaxOnly: true)
        pool.finish(ids, cancelled: false)
    }
    let extra = Array(repeating: 375, count: 810)
    let transient = pool.begin(c, limit: extra.count + 1)
    _ = try model.forward(tokenIDs: c, session: transient, argmaxOnly: true)
    _ = try model.forward(tokenIDs: extra, session: transient, argmaxOnly: true)
    pool.finish(c + extra, cancelled: true)
    for ids in [a, b] {
        let suffix = Array(repeating: 900, count: 131)
        let session = pool.begin(ids + suffix, limit: 1)
        precondition(session.length == ids.count)
        let actual = try model.forward(tokenIDs: suffix, session: session)
        pool.finish(ids + suffix, cancelled: false)
        try checkLogits(actual, prefix: ids, suffix: suffix, label: "nested restore of \(ids.count) tokens")
    }
}

// Reuse the same aligned checkpoint twice with unrelated overwrites between
// branches. The system prefix must stay independent of both user suffixes.
try autoreleasepool {
    let pool = try LFM3PrefixCache(model: model, budget: 64 << 20)
    let system = (0..<512).map { 1100 + $0 }
    let initial = pool.begin(system, limit: 1)
    _ = try model.forward(tokenIDs: system, session: initial, argmaxOnly: true)
    pool.checkpoint(system)
    pool.finish(system, cancelled: true)
    for id in [777, 888] {
        let unrelated = Array(repeating: id, count: 175)
        let other = pool.begin(unrelated, limit: 1)
        _ = try model.forward(tokenIDs: unrelated, session: other, argmaxOnly: true)
        pool.finish(unrelated, cancelled: false)
        let suffix = [id, 413, 104]
        let session = pool.begin(system + suffix, limit: 1)
        precondition(session.length == system.count)
        let actual = try model.forward(tokenIDs: suffix, session: session)
        pool.finish(system + suffix, cancelled: false)
        try checkLogits(actual, prefix: system, suffix: suffix, label: "shared checkpoint for branch \(id)")
    }
}

// A media span crosses a 512-row boundary. Two distinct inputs have exactly
// the same placeholder IDs. Only the checkpoint before the edit is reusable.
try autoreleasepool {
    let pool = try LFM3PrefixCache(model: model, budget: 64 << 20)
    let width = model.config.hiddenSize
    let prefix = Array(repeating: 811, count: 200) + Array(repeating: 125031, count: 8)
    let prompt = prefix + Array(repeating: 811, count: 792) + Array(repeating: 125031, count: 48)
        + Array(repeating: 253, count: 17)
    @MainActor func run(_ value: Float, _ scope: String, _ hit: Int, cancel: Bool = false,
                        earlier: Float = 0.04) throws {
        let media = MediaFeatures(spans: [
            .init(startRow: 200, rows: 8, values: [Float](repeating: earlier, count: 8 * width)),
            .init(startRow: 1000, rows: 48, values: [Float](repeating: value, count: 48 * width))
        ])
        let session = pool.begin(prompt, limit: 1, media: .init(scope: scope, features: media))
        precondition(session.length == hit, "Unexpected media hit at \(session.length), expected \(hit)")
        while session.length < 1024 {
            let range = session.length..<(session.length + 512)
            _ = try model.forward(tokenIDs: Array(prompt[range]), session: session, argmaxOnly: true,
                                  media: media.slice(range, width: width))
            pool.checkpoint(prompt)
        }
        let end = 1024..<prompt.count
        let result = try model.forward(tokenIDs: Array(prompt[end]), session: session,
                                       media: media.slice(end, width: width))
        pool.finish(prompt, cancelled: cancel)
        let expected = try model.forward(tokenIDs: prompt, session: LFM3Session(
            engine: model, maxContext: LFM3Session.supportedContext, fullAttentionCache: .int8), media: media)
        precondition(result.count > 100_000 && result.map(\.bitPattern) == expected.map(\.bitPattern))
        print("Media scope \(scope), reused \(hit) rows, matched \(result.count) logits")
    }
    try run(0.01, "one", 0)
    try run(0.01, "one", 1024)
    try run(0.02, "one", 512)
    try run(0.02, "one", 0, earlier: 0.05)
    try run(0.02, "two", 0, cancel: true)
    try run(0.02, "two", 0)
    precondition(pool.begin(prompt, limit: 1).length == 0)
}

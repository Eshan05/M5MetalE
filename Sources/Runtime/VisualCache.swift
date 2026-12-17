import CryptoKit
import Foundation

/// Owned by a single MediaEncoder. Only the projected FP32 rows survive a turn.
@MainActor
final class VisualCache {
    typealias Features = (values: [Float], tokens: Int)
    enum Source: Hashable {
        case image(SHA256.Digest)
        case frame(Int, Int, SHA256.Digest)
        case pair(Int, Int, SHA256.Digest)

        static func pixels(_ a: [UInt8], _ b: [UInt8]? = nil, width: Int, height: Int) -> Source {
            var hash = SHA256()
            a.withUnsafeBytes { hash.update(bufferPointer: $0) }
            if let b {
                b.withUnsafeBytes { hash.update(bufferPointer: $0) }
                return .pair(width, height, hash.finalize())
            }
            return .frame(width, height, hash.finalize())
        }
    }

    struct Stats: Encodable {
        var hits = 0, misses = 0, evictions = 0, oversized = 0
        var bytes = 0, entries = 0
    }

    private struct Entry {
        let session: Data
        let source: Source
        let features: Features
        var cost: Int { features.values.count * MemoryLayout<Float>.stride }
    }

    let budget: Int
    private var entries = [Entry]()
    private(set) var stats = Stats()

    init(budget: Int) { self.budget = budget }

    func beginBatch() {
        stats = Stats(bytes: stats.bytes, entries: entries.count)
    }

    func clear(_ session: Data) {
        entries.removeAll { $0.session == session }
        stats = Stats(bytes: entries.reduce(0) { $0 + $1.cost }, entries: entries.count)
    }

    // A small bounded LRU also caps total retained session IDs and digests.
    func resolve(_ session: Data?, _ source: @autoclosure () -> Source,
                 compute: () throws -> Features) rethrows -> Features {
        guard let session, budget > 0 else { return try compute() }
        let key = source()
        if let i = entries.firstIndex(where: { $0.session == session && $0.source == key }) {
            stats.hits += 1
            let hit = entries.remove(at: i)
            entries.append(hit)
            return hit.features
        }
        stats.misses += 1
        let entry = Entry(session: session, source: key, features: try compute())
        guard entry.cost <= budget else {
            stats.oversized += 1
            return entry.features
        }
        while stats.bytes + entry.cost > budget || entries.count >= 64 {
            stats.bytes -= entries.removeFirst().cost
            stats.evictions += 1
        }
        entries.append(entry)
        stats.bytes += entry.cost
        stats.entries = entries.count
        return entry.features
    }
}

/// Only the warm reference is disposable. Each in-flight caller holds a
/// strong local reference until it finishes encoding, even across an await.
@MainActor
final class MediaResidency<Resource: AnyObject> {
    private let pressure = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .main)
    private(set) var current: Resource?

    init() {
        pressure.setEventHandler { [weak self] in
            MainActor.assumeIsolated { self?.reclaim() }
        }
        pressure.activate()
    }

    deinit { pressure.cancel() }

    func reclaim() { current = nil }

    func acquire(_ create: () throws -> Resource) rethrows -> Resource {
        if let current { return current }
        let resource = try create()
        current = resource
        return resource
    }
}

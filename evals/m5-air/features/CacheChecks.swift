import CryptoKit
import Foundation

// Tiny synthetic rows isolate key identity, accounting and exceptional paths.
@main struct CacheChecks {
    enum Failure: Error { case encode }
    @MainActor static func main() {
        // Exercise the same pressure handler without stressing the host.
        let holder = MediaResidency<VisualCache>()
        weak var previous: VisualCache?
        do {
            let active = holder.acquire { VisualCache(budget: 1024) }
            previous = active
            precondition(holder.acquire { fatalError("Unnecessary reload") } === active)
            let source = VisualCache.Source.image(SHA256.hash(data: Data()))
            let rows = active.resolve(Data([1]), source) { ([42], 1) }
            holder.reclaim()
            precondition(holder.current == nil)
            precondition(active.resolve(Data([1]), source) { fatalError("Interrupted request") }.values == rows.values)
        }
        precondition(previous == nil)
        weak var idle: VisualCache?
        idle = holder.acquire { VisualCache(budget: 1024) }
        precondition(idle?.stats.entries == 0)
        holder.reclaim()
        precondition(idle == nil)

        let cache = VisualCache(budget: 1024)
        let session = Data("test".utf8)
        let a = [UInt8](repeating: 3, count: 24)
        let b = [UInt8](repeating: 4, count: 24)
        let pair = VisualCache.Source.pixels(a, b, width: 4, height: 2)
        let keys: Set<VisualCache.Source> = [
            pair, .pixels(b, a, width: 4, height: 2), .pixels(a, b, width: 2, height: 4),
            .pixels(a, width: 4, height: 2), .image(SHA256.hash(data: Data(a)))
        ]
        precondition(keys.count == 5)
        do {
            _ = try cache.resolve(session, pair) { throw Failure.encode }
            fatalError("Lost encoding failure")
        } catch {
            precondition(cache.stats.entries == 0 && cache.stats.bytes == 0)
        }
        var reads = 0
        func source() -> VisualCache.Source { reads += 1; return pair }
        _ = cache.resolve(nil, source()) { ([1],1) }
        _ = VisualCache(budget: 0).resolve(session, source()) { ([1],1) }
        precondition(reads == 0)
        for i in 0...64 {
            _ = cache.resolve(Data([UInt8(i)]), pair) { ([Float(i)],1) }
        }
        precondition(cache.stats.entries == 64 && cache.stats.evictions == 1 && cache.stats.bytes == 256)
        let last = cache.resolve(Data([64]), pair) { fatalError("Dropped recent entry") }
        precondition(last.values == [64])
        let first = cache.resolve(Data([0]), pair) { ([123],1) }
        precondition(first.values == [123] && cache.stats.evictions == 2)
        cache.clear(Data([64]))
        precondition(cache.stats.entries == 63 && cache.stats.bytes == 252)
    }
}

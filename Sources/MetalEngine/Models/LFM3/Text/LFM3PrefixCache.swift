import CryptoKit
import Foundation
import Metal
import os

/// A single serialized worker owns the live GPU buffers. A parked prefix
/// borrows untouched full-attention rows from those buffers. Before *any*
/// restore or forward overwrites a borrowed block, save its original bytes.
package final class LFM3PrefixCache {
    /// Bind cached rows to the actual model input, not the repeated media IDs.
    /// A boundary inside a span conservatively requires the entire span to match.
    /// Digest each projection once, outside the parked state lock.
    package struct MediaKey {
        private let scope: SHA256.Digest
        private let marks: [(start: Int, digest: SHA256.Digest)]

        package init(scope: String, features: MediaFeatures) {
            precondition(!scope.isEmpty && !features.spans.isEmpty)
            var hash = SHA256()
            hash.update(data: Data(scope.utf8))
            self.scope = hash.finalize()
            marks = features.spans.map { span in
                [span.startRow, span.rows, span.values.count].withUnsafeBytes { hash.update(bufferPointer: $0) }
                span.values.withUnsafeBytes { hash.update(bufferPointer: $0) }
                return (span.startRow, hash.finalize())
            }
        }

        fileprivate func digest(through count: Int) -> SHA256.Digest {
            marks.last(where: { $0.start < count })?.digest ?? scope
        }
    }

    // Whole INT8 pages, aligned with the 512-token prefill boundary.
    private static let rows = 128
    private static let maxEntries = 16
    private struct Entry: Sendable {
        let tokens: [Int]
        let recurrent: Data
        let shared: Bool
        let media: SHA256.Digest?
        var pending: Bool
        var blocks: [Int: Data] = [:]
        var fixedCost: Int { recurrent.count + tokens.count * MemoryLayout<Int>.stride }
        var blockCount: Int { (tokens.count + rows - 1) / rows }
    }

    private let budget: Int
    private let parked = OSAllocatedUnfairLock(initialState: [Entry]())
    private let pressure: any DispatchSourceMemoryPressure
    private let active: LFM3Session
    private let full: [MTLBuffer]
    private let strideBytes: Int
    private var prefix = [Int]()
    private var mediaKey: MediaKey?

    package init(model: LFM3GPUModel, budget: Int) throws {
        let session = try LFM3Session(engine: model, maxContext: LFM3Session.supportedContext,
                                      fullAttentionCache: .int8)
        active = session
        full = model.layers.indices.filter { model.layers[$0].type == "full_attention" }
            .flatMap { [session.kCache[$0]!, session.vCache[$0]!] }
        strideBytes = Int8KV.byteCount(heads: Self.rows * model.config.numKVHeads)
        self.budget = budget
        pressure = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical])
        let entries = parked
        pressure.setEventHandler { entries.withLock { $0.removeAll() } }
        pressure.activate()
    }

    deinit { pressure.cancel() }

    /// Reserve the prompt and every token the worker can consume this turn.
    /// The final prediction is emitted without feeding it back to the model.
    package func begin(_ ids: [Int], limit: Int, media: MediaKey? = nil) -> LFM3Session {
        precondition(!ids.isEmpty && limit > 0 && limit - 1 <= active.maxContext - ids.count)
        let end = ids.count + limit - 1
        mediaKey = media
        let current = media == nil && !prefix.isEmpty && ids.count > prefix.count && ids.starts(with: prefix)
        // All GPU commands on this session have completed. The non-Sendable
        // Metal buffers stay on the worker thread. Pressure only drops entries.
        parked.withLockUnchecked { entries in
            let match = entries.indices.filter {
                let key = entries[$0].tokens
                return (!current || key.count > prefix.count) && key.count < ids.count
                    && entries[$0].media == media?.digest(through: key.count) && ids.starts(with: key)
            }.max { entries[$0].tokens.count < entries[$1].tokens.count }
            let hit = match.map { entries.remove(at: $0) }
            let continuing = current && hit == nil
            let saveActive = !current && !prefix.isEmpty
            if budget > 0 && (saveActive || !entries.isEmpty) {
                let start = continuing ? active.length : hit?.tokens.count ?? 0
                var dirty = Set((start / Self.rows)..<((end + Self.rows - 1) / Self.rows))
                if let hit { dirty.formUnion(hit.blocks.keys) }
                protect(&entries, dirty: dirty, restoring: hit,
                        saving: saveActive ? prefix : nil, shared: false)
            }
            if continuing { return }

            prefix = []
            if var restored = hit {
                for (index, data) in restored.blocks {
                    restore(data, into: fullBlock(index))
                }
                active.position = restored.tokens.count
                restore(restored.recurrent, into: recurrentRows())
                // The restored rows now live in the GPU buffers again.
                if restored.shared {
                    restored.blocks.removeAll()
                    entries.append(restored)
                }
            } else {
                active.position = 0
                for case let history? in active.convHistory {
                    memset(history.contents(), 0, history.length)
                }
            }
        }
        return active
    }

    /// The rest of this turn only appends after a complete prefill block.
    package func checkpoint(_ ids: [Int]) {
        guard budget > 0, active.length > 0 else { return }
        precondition(active.length.isMultiple(of: Self.rows))
        parked.withLockUnchecked { entries in
            protect(&entries, dirty: [], saving: Array(ids.prefix(active.length)), shared: true)
        }
    }

    package func finish(_ ids: [Int], cancelled: Bool) {
        precondition(active.length <= ids.count)
        if mediaKey != nil {
            // Only aligned, completed prefill checkpoints may survive media turns.
            // Never expose a generated suffix through the text-only fast path.
            mediaKey = nil
            prefix = []
            parked.withLock { entries in
                if cancelled { entries.removeAll { $0.pending } }
                else { for i in entries.indices { entries[i].pending = false } }
            }
        } else {
            prefix = cancelled ? [] : Array(ids.prefix(active.length))
        }
    }

    private var blockBytes: Int { full.count * strideBytes }

    /// Decide which entries fit before taking any copies. A newly parked
    /// conversation has first priority unless the overlap alone is too large.
    private func protect(_ entries: inout [Entry], dirty: Set<Int>, restoring hit: Entry? = nil,
                         saving tokens: [Int]?, shared: Bool) {
        let reserved = hit.map { $0.fixedCost + $0.blocks.count * blockBytes } ?? 0
        var remaining = budget - reserved
        let regions = tokens == nil ? [] : recurrentRows()
        // When switching to a media request, a displaced live prefix is text.
        let digest = shared ? mediaKey?.digest(through: active.length) : nil
        var save = false
        if let tokens {
            precondition(tokens.count == active.length)
            let fixed = regions.reduce(tokens.count * MemoryLayout<Int>.stride) { $0 + $1.count }
            let cost = fixed + dirty.count(where: { $0 * Self.rows < tokens.count }) * blockBytes
            if cost <= remaining {
                entries.removeAll { $0.media == digest && $0.tokens == tokens }
                remaining -= cost
                save = true
            }
        }
        var slots = Self.maxEntries - (save ? 1 : 0) - (hit?.shared == true ? 1 : 0)
        for i in entries.indices.reversed() {
            let missing = dirty.count { $0 < entries[i].blockCount && entries[i].blocks[$0] == nil }
            let cost = entries[i].fixedCost + (entries[i].blocks.count + missing) * blockBytes
            if cost > remaining || slots == 0 {
                entries.remove(at: i)
            } else {
                remaining -= cost
                slots -= 1
            }
        }
        if save, let tokens {
            entries.append(Entry(tokens: tokens, recurrent: snapshot(regions), shared: shared,
                                 media: digest, pending: digest != nil))
        }
        var copies: [Int: Data] = [:]
        for i in entries.indices {
            for index in dirty where index < entries[i].blockCount && entries[i].blocks[index] == nil {
                // All borrowers without a private copy refer to the same bytes.
                if copies[index] == nil { copies[index] = snapshot(fullBlock(index)) }
                entries[i].blocks[index] = copies[index]
            }
        }
    }

    private func fullBlock(_ index: Int) -> [UnsafeMutableRawBufferPointer] {
        full.map { buffer in
            precondition((index + 1) * strideBytes <= buffer.length)
            return UnsafeMutableRawBufferPointer(start: buffer.contents() + index * strideBytes, count: strideBytes)
        }
    }

    private func snapshot(_ regions: [UnsafeMutableRawBufferPointer]) -> Data {
        var data = Data(count: regions.reduce(0) { $0 + $1.count })
        data.withUnsafeMutableBytes { bytes in
            var offset = 0
            for row in regions {
                memcpy(bytes.baseAddress! + offset, row.baseAddress!, row.count)
                offset += row.count
            }
        }
        return data
    }

    private func restore(_ data: Data, into regions: [UnsafeMutableRawBufferPointer]) {
        data.withUnsafeBytes { bytes in
            var offset = 0
            for row in regions {
                memcpy(row.baseAddress!, bytes.baseAddress! + offset, row.count)
                offset += row.count
            }
            precondition(offset == data.count)
        }
    }

    // Convolution and the sliding ring change even on short appends. Always
    // save their live state, preserving physical order across ring wrap.
    private func recurrentRows() -> [UnsafeMutableRawBufferPointer] {
        var result: [UnsafeMutableRawBufferPointer] = []
        let model = active.engine
        let cfg = model.config
        let rowBytes = cfg.numKVHeads * cfg.headDim * MemoryLayout<Float>.stride
        let rows = min(active.length, cfg.slidingWindow)
        let first = (active.length - rows) & Int(active.slidingCacheMask)
        for i in model.layers.indices {
            if let history = active.convHistory[i] {
                result.append(.init(start: history.contents(), count: history.length))
            } else if model.layers[i].type == "sliding_attention" {
                for buffer in [active.kCache[i]!, active.vCache[i]!] {
                    let tail = min(rows, buffer.length / rowBytes - first)
                    result.append(.init(start: buffer.contents() + first * rowBytes, count: tail * rowBytes))
                    if tail < rows { result.append(.init(start: buffer.contents(), count: (rows - tail) * rowBytes)) }
                }
            }
        }
        return result
    }
}

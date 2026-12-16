/// Greedy text and media-conditioned generation on a single model executor. Submit and cancel between
/// steps. Each step advances all active rows before admitting new work.
/// Sessions and all scratch are owned by this executor, never by caller threads.
public final class ContinuousBatch {
    public struct Event {
        public let id: Int
        public let token: Int?
        public let finished: Bool
    }
    public enum Failure: Error { case invalidCapacity, invalidRequest, duplicateID, queueFull }
    private struct Request {
        let id: Int
        let prompt: [Int]
        let media: MediaFeatures?
        let limit: Int
    }
    private struct Active {
        let id: Int
        let limit: Int
        let session: LFM3Session
        var last: Int
        var emitted: Int
    }
    private struct Admission {
        let progress = LFM3GPUModel.AdmissionProgress()
        let request: Request
        let session: LFM3Session
    }
    private var prefilling: [Admission] = []
    private let adaptiveAdmission: Bool
    public var prefillCount: Int { prefilling.count }
    private let model: LFM3GPUModel
    private let capacity: Int
    private let precision: LFM3Session.FullAttentionCache
    private let groupShortPrompts: Bool
    private let suppressed: [UInt32]
    private let stop: Set<Int>
    private var waiting: [Request] = []
    private var running: [Active] = []
    public var isEmpty: Bool { waiting.isEmpty && running.isEmpty && prefilling.isEmpty }
    public var activeCount: Int { running.count }

    public init(model: LFM3GPUModel, capacity: Int = 4,
                precision: LFM3Session.FullAttentionCache = .float32,
                stop: Set<Int> = [124900, 125014], groupShortPrompts: Bool = false,
                adaptiveAdmission: Bool = false, suppressing: [UInt32] = []) throws {
        self.adaptiveAdmission = adaptiveAdmission
        guard suppressing.count < model.config.vocabSize,
              suppressing.allSatisfy({ $0 < model.config.vocabSize }) else { throw Failure.invalidRequest }
        self.suppressed = suppressing
        guard (1...4).contains(capacity) else { throw Failure.invalidCapacity }
        self.model = model
        self.capacity = capacity
        self.precision = precision
        self.groupShortPrompts = groupShortPrompts
        self.stop = stop
    }

    /// Each span replaces an ordered, nonoverlapping range of placeholder rows.
    /// Feed precomputed features only at admission. Decode reuses the session's KV.
    public func submit(id: Int, prompt: [Int], limit: Int, media: MediaFeatures? = nil) throws {
        guard !prompt.isEmpty, limit > 0, prompt.count <= LFM3Session.supportedContext,
              limit <= LFM3Session.supportedContext - prompt.count + 1,
              prompt.allSatisfy({ (0..<model.config.vocabSize).contains($0) }) else {
            throw Failure.invalidRequest
        }
        if let media {
            guard !media.spans.isEmpty else { throw Failure.invalidRequest }
            var end = 0
            for span in media.spans {
                guard span.startRow >= end, span.startRow <= prompt.count, span.rows > 0,
                      span.rows <= prompt.count - span.startRow,
                      span.values.count == span.rows * model.config.hiddenSize else {
                    throw Failure.invalidRequest
                }
                end = span.startRow + span.rows
            }
        }
        guard !running.contains(where: { $0.id == id }),
              !prefilling.contains(where: { $0.request.id == id }),
              !waiting.contains(where: { $0.id == id }) else { throw Failure.duplicateID }
        guard waiting.count < 64 else { throw Failure.queueFull }
        waiting.append(Request(id: id, prompt: prompt, media: media, limit: limit))
    }

    /// Drain a closed single-request batch. No new admissions or callbacks
    /// into this executor are allowed during prepared decoding.
    package func finishSingle(onToken: (Int) throws -> Void) throws {
        guard capacity == 1, running.count == 1, waiting.isEmpty, prefilling.isEmpty else { throw Failure.invalidRequest }
        let row = running.removeLast()
        try model.decodePrepared(from: row.last, session: row.session, limit: row.limit - row.emitted,
                                 suppressing: suppressed, stop: stop) { token in
            if !stop.contains(token) { try onToken(token) }
        }
    }

    public func cancel(id: Int) {
        prefilling.removeAll { $0.request.id == id }
        waiting.removeAll { $0.id == id }
        running.removeAll { $0.id == id }
    }

    /// On a GPU failure, discard potentially mutated KV and convolution state.
    /// Retry affected requests from their original prompts.
    public func step() throws -> [Event] {
        var events: [Event] = []
        var next: [Active] = []
        func consume(_ token: Int, _ id: Int, _ limit: Int, _ session: LFM3Session, _ count: Int) {
            let eos = stop.contains(token)
            let done = eos || count == limit
            events.append(Event(id: id, token: eos ? nil : token, finished: done))
            if !done { next.append(Active(id: id, limit: limit, session: session, last: token, emitted: count)) }
        }
        do {
            if !running.isEmpty {
                let tokens = try model.decodeStep(running.map(\.last), sessions: running.map(\.session),
                                                  suppressing: suppressed)
                for (row, token) in zip(running, tokens) {
                    consume(token, row.id, row.limit, row.session, row.emitted + 1)
                }
            }
            if adaptiveAdmission {
                // Reserve seats FIFO, then rotate partial prompts. Even a flood
                // of one-token requests cannot starve a partially admitted row.
                while next.count + prefilling.count < capacity, let request = waiting.first {
                    let session = try LFM3Session(engine: model, maxContext: request.prompt.count + request.limit - 1,
                                                  fullAttentionCache: precision)
                    prefilling.append(Admission(request: request, session: session))
                    waiting.removeFirst()
                }
                if !prefilling.isEmpty {
                    let row = prefilling.removeFirst()
                    let r = row.request
                    // Keep efficient 512-row projections. With an active stream,
                    // yield between groups of layers instead of shrinking the tile.
                    let budget = LFM3Session.prefillBatchSize
                    let split = !next.isEmpty && r.prompt.count - row.session.length > budget / 2
                    let progress = split || row.progress.isPaused ? row.progress : nil
                    if let id = try model.admitSlice(r.prompt, media: r.media, session: row.session,
                                                     budget: budget, suppressing: suppressed,
                                                     progress: progress) {
                        consume(id, r.id, r.limit, row.session, 1)
                    } else {
                        prefilling.append(row)
                    }
                }
            } else if next.count < capacity, !waiting.isEmpty {
                // Bound the packed workspace and avoid delaying active decoders
                // behind a burst. Only group short prompts on an idle executor.
                var count = 1
                if groupShortPrompts && running.isEmpty {
                    let short = waiting.prefix(capacity).prefix { $0.media == nil && (2...64).contains($0.prompt.count) }
                    count = max(1, short.count)
                }
                let incoming = waiting.prefix(count)
                let sessions = try incoming.map {
                    try LFM3Session(engine: model, maxContext: $0.prompt.count + $0.limit - 1,
                                    fullAttentionCache: precision)
                }
                let tokens: [Int]
                if let media = waiting[0].media {
                    // Media prompts can be long and have separate embedding spans.
                    // Admit one with normal chunked prefill. Subsequent steps share decode.
                    let logits = try model.forward(tokenIDs: waiting[0].prompt, session: sessions[0],
                                                   argmaxOnly: true, media: media, suppressing: suppressed)
                    tokens = [Int(logits[0])]
                } else {
                    tokens = try model.startPrompts(incoming.map(\.prompt), sessions: sessions, suppressing: suppressed)
                }
                for (i, request) in incoming.enumerated() {
                    consume(tokens[i], request.id, request.limit, sessions[i], 1)
                }
                waiting.removeFirst(count)
            }
            running = next
            return events
        } catch {
            prefilling.removeAll()
            running.removeAll()
            throw error
        }
    }
}

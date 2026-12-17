import Darwin
import Foundation
import MetalEngine

// Private line protocol. The HTTP adapter constructs control tokens. All client
// text, including tool output and strings resembling special tokens, goes through BPE.
struct Turn: Decodable, Sendable {
    enum Piece: Decodable {
        case control(Int)
        case text(String)
        init(from decoder: Decoder) throws {
            let value = try decoder.singleValueContainer()
            if let id = try? value.decode(Int.self) {
                guard (124899...124902).contains(id) || (125017...125026).contains(id) else {
                    throw ContinuousBatch.Failure.invalidRequest
                }
                self = .control(id)
            } else {
                self = .text(try value.decode(String.self))
            }
        }
    }
    struct Attachment: Decodable, Sendable {
        let at: Int // boundary between trusted template pieces
        let image: String?
        let wave: String?
        let video: String?
        let soundtrack: Bool?
    }
    let attachments: [Attachment]?
    let cacheSession: String?
    let prefixScope: String?
    let pieces: [Piece]
    let limit: Int

    func encode(_ tokenizer: OmniTokenizer, beforePiece: ((Int, Int) -> Void)? = nil) -> ([Int], Int?) {
        let chunk = LFM3Session.prefillBatchSize
        var ids = [124894]
        // Only template controls can delimit the system/tool block. Capture
        // its last complete chunk without changing the prefill partition.
        let hasSystem = pieces.count >= 2 && {
            if case .control(124899) = pieces[0], case .text("system\n") = pieces[1] { return true }
            return false
        }()
        var sharedEnd: Int?
        for (index, piece) in pieces.enumerated() {
            beforePiece?(index, ids.count)
            switch piece {
            case .control(let id):
                ids.append(id)
                if hasSystem, sharedEnd == nil, id == 124900 { sharedEnd = ids.count / chunk * chunk }
            case .text(let text): ids += tokenizer.encode(text)
            }
            if ids.count >= LFM3Session.supportedContext { break }
        }
        return (ids, sharedEnd)
    }
}

// A single worker owns its Metal queue. The parent writes a blank line to
// cancel and waits for "done" before submitting another turn.
func runAgentWorker() async throws {
    let store = try OllamaModel(name: "lfm3-omni:latest")
    async let vocabulary = OmniTokenizer(store: store, decoding: true)
    let flags = CommandLine.arguments.dropFirst(2)
    let prepared = flags.contains("--prepared")
    let stats = flags.contains("--stats")
    let layout: MetalContext.ProjectionLayout
    switch (flags.contains("--paired-rows"), flags.contains("--four-rows")) {
    case (false, false): layout = .standard
    case (true, false): layout = .paired
    case (false, true): layout = .fourRows
    case (true, true): throw ContinuousBatch.Failure.invalidRequest
    }
    let context = try MetalContext(projectionLayout: layout)
    let model = try LFM3GPUModel(leanFrom: store, ctx: context,
                                 quantizedHead: flags.contains("--fast-head"))
    let tokenizer = try await vocabulary
    let suppressed: [UInt32] = [124899, 125012, 125015, 125032]
    let stops: Set<Int> = [124900, 125014, 124895]
    let capacity = LFM3Session.supportedContext
    let mib = flags.first { $0.hasPrefix("--prefix-cache-mib=") }.map {
        Int($0.dropFirst("--prefix-cache-mib=".count)) ?? -1
    } ?? 64
    guard (0...4096).contains(mib) else { throw ContinuousBatch.Failure.invalidRequest }
    let cache = try LFM3PrefixCache(model: model, budget: mib * 1024 * 1024)
    let tailCheckpoints = mib > 0 && !flags.contains("--no-tail-checkpoint")
    let mediaPrefixes = mib > 0 && !flags.contains("--no-media-prefix")
    let chunk = LFM3Session.prefillBatchSize
    func send(_ message: String) throws {
        try FileHandle.standardOutput.write(contentsOf: Data((message + "\n").utf8))
    }
    func cancelled() -> Bool {
        var fd = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
        guard poll(&fd, 1, 0) > 0 else { return false }
        _ = readLine()
        return true
    }
    try send("ready")
    let acceptsMedia = flags.contains("--chat-media")
    let media = acceptsMedia || flags.contains("--chat-images") ? await HTTPMedia() : nil
    func runTurn(_ turn: Turn, input: MediaEncoder.Input?) throws {
        var (ids, sharedEnd) = input.map { ($0.ids, nil as Int?) } ?? turn.encode(tokenizer)
        let features = input?.media
        guard ids.count < capacity, turn.limit > 0 else {
            try send("error context")
            return
        }
        let limit = min(turn.limit, capacity - ids.count)
        // Preserve the exact fresh prefill partition. Keep a fallback before
        // the first attachment so edits can still reuse the tool catalog.
        var mediaKey: LFM3PrefixCache.MediaKey?
        var beforeMedia: Int?
        if mediaPrefixes, let features, let first = features.spans.first, ids.count > chunk,
           let scope = turn.prefixScope, (1...160).contains(scope.utf8.count) {
            mediaKey = .init(scope: scope, features: features)
            beforeMedia = first.startRow / chunk * chunk
        }
        let pooled = input == nil || mediaKey != nil
        let session: LFM3Session
        if pooled {
            session = cache.begin(ids, limit: limit, media: mediaKey)
        } else {
            session = try LFM3Session(engine: model, maxContext: ids.count + limit - 1, fullAttentionCache: .int8)
        }
        // Save only a fresh long prefill. Appending turns already have an
        // exact live prefix. Never change the partition or cache the final token.
        let checkpointTail = input == nil && tailCheckpoints && session.length == 0 && ids.count >= 4096
        try send("start \(ids.count) \(session.length)")
        var generated = 0
        var reason = "length"
        func emit(_ id: Int) throws {
            generated += 1
            if stops.contains(id) { reason = "stop"; return }
            if id >= 124893 {
                try send("control \(id)")
            } else {
                try send("bytes " + Data(try tokenizer.decodeBytes([id])).base64EncodedString())
            }
            ids.append(id)
            if stats && generated.isMultiple(of: 32) { try send("peak " + peakFootprintMB()) }
        }
        while generated < limit {
            if cancelled() { reason = "cancelled"; break }
            let end = min(session.length + chunk, ids.count)
            let rows = session.length..<end
            let slice = features?.slice(rows, width: model.config.hiddenSize)
            let result = try model.forward(tokenIDs: Array(ids[rows]), session: session,
                                           argmaxOnly: true, media: slice, suppressing: suppressed)
            if end < ids.count {
                if end == sharedEnd || end == beforeMedia ||
                    ((checkpointTail || mediaKey != nil) && ids.count - end <= chunk) {
                    cache.checkpoint(ids)
                }
                continue
            }
            let id = Int(result[0])
            try emit(id)
            if reason == "stop" { break }
            if prepared && generated < limit {
                do {
                    try model.decodePrepared(from: id, session: session, limit: limit - generated,
                                             suppressing: suppressed, stop: stops) { token in
                        if cancelled() { throw CancellationError() }
                        try emit(token)
                    }
                } catch is CancellationError {
                    reason = "cancelled"
                }
                break
            }
        }
        if stats { try send("peak " + peakFootprintMB()) }
        if pooled { cache.finish(ids, cancelled: reason == "cancelled") }
        try send("done \(reason) \(generated)")
    }
    while let line = readLine() {
        if line.isEmpty { continue }
        let turn = try JSONDecoder().decode(Turn.self, from: Data(line.utf8))
        var input: MediaEncoder.Input?
        if let parts = turn.attachments {
            guard let media, !parts.isEmpty, acceptsMedia || parts.allSatisfy({ $0.image != nil && $0.wave == nil && $0.video == nil })
            else { try send("error media"); continue }
            do {
                input = try await media.prepare(turn: turn, width: model.config.hiddenSize, tokenizer: tokenizer)
                guard input != nil else { throw ContinuousBatch.Failure.invalidRequest }
            } catch MediaEncoder.HistoryError.context, NativeVideo.Failure.insufficientContext {
                try send("error context")
                continue
            } catch {
                try send("error media")
                continue
            }
        }
        try autoreleasepool { try runTurn(turn, input: input) }
    }
}

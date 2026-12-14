import Foundation
import Metal

/// One mono utterance. Call serially, on a worker outside any audio callback.
/// Drafts replace the previous hypothesis. Only finish() returns a final result.
public final class LFM3TranscriptionStream {
    public enum Failure: Error {
        case invalidRate, invalidSamples, emptyInput, tooLong, closed
    }

    public static let maximumSeconds = 20
    private let audio: LFM3AudioEncoder.Stream
    private let model: LFM3GPUModel
    private let tokenizer: OmniTokenizer
    private let drafts: Bool
    private var samples = 0
    private var nonzero = false
    private var closed = false
    private var previous = ""
    private var lastDraft = 0
    private var decoder: TranscriptDecoder?

    /// Input samples are normalized Float PCM at a fixed rate in 8–192 kHz.
    public init(store: OllamaModel, sampleRate: Int = 16000, drafts: Bool = true) throws {
        guard (8000...192000).contains(sampleRate) else { throw Failure.invalidRate }
        self.drafts = drafts
        audio = LFM3AudioEncoder.Stream(LFM3AudioEncoder(store: store), LFM3AudioFrontend(),
                                        rate: sampleRate, chunk: drafts ? 2 : 32, expectedTokens: nil)
        tokenizer = try OmniTokenizer(store: store, decoding: true)
        model = try LFM3GPUModel(leanFrom: store, ctx: MetalContext())
    }

    /// Returns a new draft only when more complete audio blocks are available.
    /// Discard the stream on error. Overlong inputs are never silently truncated.
    public func push(_ packet: [Float]) throws -> String? {
        try push(packet, stopping: { false })
    }

    // The recorder can stop while a draft is being decoded. Only that
    // disposable pass may be interrupted. Still consume every PCM sample.
    package func push(_ packet: [Float], stopping: () -> Bool) throws -> String? {
        guard !closed else { throw Failure.closed }
        do {
            guard packet.count <= Self.maximumSeconds * audio.rate - samples else { throw Failure.tooLong }
            guard packet.allSatisfy(\.isFinite) else { throw Failure.invalidSamples }
            guard !packet.isEmpty else { return nil }
            samples += packet.count
            nonzero = nonzero || packet.contains { $0 != 0 }
            try audio.push(packet[...])
            // Keep enough initial context for a useful hypothesis. As the
            // transcript grows, leave time to verify it before the next draft.
            let stride = audio.availableTokens < 128 ? 2 : 4
            guard drafts, nonzero, audio.availableTokens >= 16,
                  audio.availableTokens >= lastDraft + stride, !stopping() else { return nil }
            lastDraft = audio.availableTokens
            let text = try transcribe(audio.preview(), tokens: lastDraft, stopping: stopping)
            guard text != previous else { return nil }
            previous = text
            return text
        } catch {
            closed = true
            throw error
        }
    }

    /// Flush the final partial window and verify the transcript against all audio.
    public func finish() throws -> String {
        guard !closed else { throw Failure.closed }
        closed = true
        defer { decoder = nil }
        guard samples > 0 else { throw Failure.emptyInput }
        guard nonzero else { return "NO SPEECH" }
        try audio.push([], end: true)
        return try transcribe(audio.output, tokens: audio.availableTokens, final: true)
    }

    private func transcribe(_ values: [Float], tokens: Int, final: Bool = false, stopping: () -> Bool = { false }) throws -> String {
        let pass = try decoder ?? TranscriptDecoder(model: model, tokenizer: tokenizer)
        if !final { decoder = pass }
        guard let ids = try pass.decode(values, rows: tokens, final: final, stopping: stopping) else { return previous }
        return try tokenizer.decode(ids).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Private to one utterance. Retain the causal audio prefix and use the last
/// complete draft only to propose tokens. Every output is selected again.
private final class TranscriptDecoder {
    private let session: LFM3Session
    private let header = [124894, 124899, 5922, 207, 125009]
    private let instruction: [Int]
    private let suppressed: [UInt32] = [124899, 125012, 125015, 125032]
    private let stop: Set<Int> = [124900, 125014]
    private let limit = 128
    private var prefix = [Float]()
    private var history = [Data]()
    private var hints = [Int]()
    private var trail = [Int: MTLBuffer]()
    private var model: LFM3GPUModel { session.engine }

    init(model: LFM3GPUModel, tokenizer: OmniTokenizer) throws {
        instruction = [125010] + tokenizer.encode("Transcribe the audio. Output only the transcript.")
            + [124900, 207, 124899, 63514, 207, 124901, 124902]
        // The bound is below the sliding ring threshold. Rewinding cannot
        // discard older keys needed by the accepted prefix.
        session = try LFM3Session(engine: model, maxContext: header.count + 256 + instruction.count + limit)
    }

    private func prefill(_ values: [Float], rows: Int, final: Bool) throws -> Int {
        let prompt = header + Array(repeating: 125031, count: rows) + instruction
        let width = model.config.hiddenSize
        // A backend change can replace previously emitted features. Validate
        // the actual vectors, since audio placeholders all have the same ID.
        if !values.starts(with: prefix) {
            prefix.removeAll()
            history.removeAll()
        }
        session.position = prefix.isEmpty ? 0 : header.count + prefix.count / width
        let buffers = session.convHistory.compactMap { $0 }
        for (i, buffer) in buffers.enumerated() {
            if history.isEmpty {
                memset(buffer.contents(), 0, buffer.length)
            } else {
                history[i].copyBytes(to: buffer.contents().assumingMemoryBound(to: UInt8.self), count: buffer.length)
            }
        }
        func append(to end: Int) throws -> Int {
            let start = session.position
            let low = max(start, header.count)
            let high = min(end, header.count + rows)
            let span = low..<high
            let media = !span.isEmpty ? MediaFeatures(startRow: low - start, rows: span.count,
                values: Array(values[(low - header.count) * width..<(high - header.count) * width])) : nil
            return Int(try model.forward(tokenIDs: Array(prompt[start..<end]), session: session,
                                         argmaxOnly: true, media: media, suppressing: suppressed)[0])
        }
        // After the audio backend is settled, advance by complete tiles,
        // leaving at least one tile for the mutable end and instruction.
        let cut = min((prompt.count / 32 - 1) * 32, (header.count + rows) / 32 * 32)
        if !final, rows >= 64, cut > session.position, model.ctx.device.supportsFamily(.apple10) {
            _ = try append(to: cut)
            prefix = Array(values.prefix((cut - header.count) * width))
            history = buffers.map { Data(bytes: $0.contents(), count: $0.length) }
        }
        return try append(to: prompt.count)
    }

    // Rejoin the previous transcript after a changed spelling or punctuation.
    // A wrong proposal costs a verification step and cannot force a token.
    private func proposal(after ids: [Int]) -> [Int]? {
        guard ids.count < limit - 1 else { return nil }
        let match: Int
        if ids.count < hints.count, hints.starts(with: ids) {
            match = ids.count - 1
        } else if ids.count >= 2, hints.count >= 3, let i = (1..<(hints.count - 1)).reversed().first(where: {
            hints[$0] == ids.last! && hints[$0 - 1] == ids[ids.count - 2]
        }) {
            match = i
        } else { return nil }
        return Array(hints[match...].prefix(min(4, limit - ids.count)))
    }

    func decode(_ values: [Float], rows: Int, final: Bool, stopping: () -> Bool) throws -> [Int]? {
        let first = try prefill(values, rows: rows, final: final)
        var ids = [Int]()
        if !stop.contains(first) { ids.append(first) }
        while let last = ids.last, ids.count < limit {
            if stopping() { return nil }
            if model.ctx.device.supportsFamily(.apple10), let inputs = proposal(after: ids) {
                let predictions = try model.verify(inputs, session: session, suppressing: suppressed, trail: &trail)
                ids.append(contentsOf: predictions.prefix { !stop.contains($0) })
                if stop.contains(predictions.last!) { break }
            } else {
                let token = try model.decodeStep([last], sessions: [session], suppressing: suppressed)[0]
                if stop.contains(token) { break }
                ids.append(token)
            }
        }
        hints = ids
        return ids
    }
}

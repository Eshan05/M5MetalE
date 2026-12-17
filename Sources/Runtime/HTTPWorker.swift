import Foundation
import MetalEngine

// One command advances one scheduler step. The adapter owns the sockets and
// assigns monotonically increasing IDs. No client supplies a worker command.
private struct Tick: Decodable, Sendable {
    struct Job: Decodable, Sendable {
        let id: Int
        let turn: Turn?
        let media: MediaRequest?
        let transcribe: Bool?
    }
    let submit: [Job]
    let cancel: [Int]
}

private struct Progress: Encodable, Sendable {
    let lines: [Int: [String]]
    let decoding: Int
    let prefilling: Int
    let preparing: Int
}

// Frame reading needs the main actor. Give vision its own Metal command
// context so a movie never owns the language model's decode queue.
@MainActor
final class HTTPMedia {
    private let encoders = MediaResidency<MediaEncoder>()

    func prepare(turn: Turn?, request: MediaRequest? = nil, transcription: Bool = false,
                 width: Int, tokenizer: OmniTokenizer) async throws -> MediaEncoder.Input? {
        let encoder = try encoders.acquire {
            try MediaEncoder(store: OllamaModel(name: "lfm3-omni:latest"), context: MetalContext(),
                             hiddenSize: width, tokenizer: tokenizer, cacheBytes: mediaCacheBudget())
        }
        encoder.cache.beginBatch()
        var input: MediaEncoder.Input?
        if let turn {
            input = try await encoder.prepareChat(turn)
        } else if let request {
            input = try await encoder.prepare(request, uploaded: true, transcription: transcription)
        } else {
            throw ContinuousBatch.Failure.invalidRequest
        }
        if encoder.cache.budget > 0, turn?.cacheSession != nil || request?.cacheSession != nil {
            input?.visualStats = encoder.cache.stats
        }
        return input
    }
}

private actor HTTPExecutor {
    private let tokenizer: OmniTokenizer
    private let batch: ContinuousBatch
    private let width: Int
    private let media: HTTPMedia
    private var pending = [Tick.Job]()
    private var preparation: (id: Int, task: Task<Void, Never>)?
    private var generated = [Int: Int]()
    private var lines = [Int: [String]]()

    init(media: HTTPMedia) async throws {
        self.media = media
        let flags = CommandLine.arguments.dropFirst(2)
        let layout: MetalContext.ProjectionLayout = flags.contains("--paired-rows") ? .paired :
            flags.contains("--four-rows") ? .fourRows : .standard
        let store = try OllamaModel(name: "lfm3-omni:latest")
        async let vocabulary = OmniTokenizer(store: store, decoding: true)
        let model = try LFM3GPUModel(leanFrom: store, ctx: MetalContext(projectionLayout: layout),
                                     quantizedHead: flags.contains("--fast-head"))
        tokenizer = try await vocabulary
        width = model.config.hiddenSize
        batch = try ContinuousBatch(model: model, precision: .int8, stop: [124900, 125014, 124895],
                                    adaptiveAdmission: true, suppressing: [124899, 125012, 125015, 125032])
    }

    private func enqueue(_ id: Int, _ ids: [Int], _ limit: Int, features: MediaFeatures? = nil,
                         visual: VisualCache.Stats? = nil) {
        do {
            try batch.submit(id: id, prompt: ids, limit: limit, media: features)
            generated[id] = 0
            let stats = visual.map { " \($0.hits) \($0.misses)" } ?? ""
            lines[id] = ["start \(ids.count) 0" + stats]
        } catch {
            lines[id] = ["error context"]
        }
    }

    private func prepared(_ job: Tick.Job, input: MediaEncoder.Input?, error: String? = nil) {
        guard preparation?.id == job.id else { return } // cancelled while reading
        preparation = nil
        if let error {
            lines[job.id] = ["error " + error]
        } else if let input {
            let limit = job.turn.map { min($0.limit, LFM3Session.supportedContext - input.ids.count) }
                ?? job.media?.limit ?? 64
            enqueue(job.id, input.ids, limit, features: input.media, visual: input.visualStats)
        } else {
            // Only transcription of exactly silent PCM reaches this branch.
            lines[job.id] = ["start 0 0", "bytes " + Data("NO SPEECH".utf8).base64EncodedString(), "done stop 0"]
        }
    }

    func step(_ tick: Tick) throws -> Progress {
        for id in tick.cancel {
            if preparation?.id == id {
                preparation?.task.cancel()
                preparation = nil
            }
            pending.removeAll { $0.id == id }
            batch.cancel(id: id)
            generated[id] = nil
            lines[id] = nil
        }
        for job in tick.submit {
            if let turn = job.turn, turn.attachments == nil {
                let ids = turn.encode(tokenizer).0
                enqueue(job.id, ids, min(turn.limit, LFM3Session.supportedContext - ids.count))
            } else if job.media != nil || job.turn?.attachments != nil {
                pending.append(job)
            } else {
                lines[job.id] = ["error media"]
            }
        }
        if preparation == nil, let job = pending.first {
            pending.removeFirst()
            let task = Task { @MainActor [media, width, tokenizer] in
                do {
                    try Task.checkCancellation()
                    let result = try await media.prepare(turn: job.turn, request: job.media,
                                                         transcription: job.transcribe == true,
                                                         width: width, tokenizer: tokenizer)
                    await self.prepared(job, input: result)
                } catch MediaEncoder.HistoryError.context, NativeVideo.Failure.insufficientContext {
                    await self.prepared(job, input: nil, error: "context")
                } catch {
                    await self.prepared(job, input: nil, error: "media")
                }
            }
            preparation = (job.id, task)
        }
        for event in try batch.step() {
            let id = event.id
            generated[id, default: 0] += 1
            if let token = event.token {
                let piece = token >= 124893 ? "control \(token)" :
                    "bytes " + Data(try tokenizer.decodeBytes([token])).base64EncodedString()
                lines[id, default: []].append(piece)
            }
            if event.finished {
                let reason = event.token == nil ? "stop" : "length"
                let count = generated.removeValue(forKey: id) ?? 0
                lines[id, default: []].append("done \(reason) \(count)")
            }
        }
        defer { lines = [:] }
        return Progress(lines: lines, decoding: batch.activeCount, prefilling: batch.prefillCount,
                        preparing: pending.count + (preparation == nil ? 0 : 1))
    }
}

func runHTTPWorker() async throws {
    let executor = try await HTTPExecutor(media: HTTPMedia())
    let encoder = JSONEncoder(), decoder = JSONDecoder()
    let out = FileHandle.standardOutput
    try out.write(contentsOf: Data("ready\n".utf8))
    while let line = readLine() {
        let tick = try decoder.decode(Tick.self, from: Data(line.utf8))
        let progress = try await executor.step(tick)
        var data = try encoder.encode(progress)
        data.append(10)
        try out.write(contentsOf: data)
    }
}

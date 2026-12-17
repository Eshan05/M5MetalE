import AVFoundation
import CryptoKit
import Foundation
import ImageIO
import MetalEngine

struct MediaRequest: Decodable, Sendable {
    let cacheSession: String?
    let prompt: String
    let image: String?
    let wave: String?
    let video: String?
    let frames: Int?
    let soundtrack: Bool?
    let limit: Int?
}

private struct BatchReply: Encodable {
    let text: [String]
    let inputLengths: [Int]
    let generated: [[Int]]
    let sampleTimes: [[Double]]
    let videoInfo: [NativeVideo.Info?]?
    let tokenTimesMS: [[Double]]?
    let preparedMS: Double
    let firstTokenMS: [Double?]
    let completedMS: [Double]
    let maxActive: Int
    let peakMB: Double?
    let visualCache: VisualCache.Stats?
}

/// Sample the middle of each equal time interval. This is an ordered series
/// of still images, without the movie soundtrack or a temporal encoder.
private func sampleFrames(_ path: String, count: Int, uploaded: Bool) async throws -> [(CGImage, Double)] {
    let asset = AVURLAsset(url: URL(fileURLWithPath: path), options: uploaded ?
        [AVURLAssetReferenceRestrictionsKey: AVAssetReferenceRestrictions.forbidAll.rawValue] : nil)
    let duration = try await asset.load(.duration).seconds
    guard duration.isFinite && duration > 0 else { throw ContinuousBatch.Failure.invalidRequest }
    let reader = AVAssetImageGenerator(asset: asset)
    reader.appliesPreferredTrackTransform = true
    reader.maximumSize = CGSize(width: 768, height: 768)
    reader.requestedTimeToleranceAfter = .zero
    reader.requestedTimeToleranceBefore = .zero
    var output: [(CGImage, Double)] = []
    for i in 0..<count {
        let time = CMTime(seconds: duration * (Double(i) + 0.5) / Double(count), preferredTimescale: 60000)
        let (image, actual) = try await reader.image(at: time)
        output.append((image, actual.seconds))
    }
    return output
}

@MainActor
final class MediaEncoder {
    typealias Features = VisualCache.Features
    let tokenizer: OmniTokenizer
    let hiddenSize: Int
    let vision: LFM3VisionGPUModel
    let audio: LFM3AudioEncoder
    let frontend = LFM3AudioFrontend()
    let cache: VisualCache

    init(store: OllamaModel, context: MetalContext, hiddenSize: Int, tokenizer: OmniTokenizer, cacheBytes: Int) {
        self.hiddenSize = hiddenSize
        cache = VisualCache(budget: cacheBytes)
        self.tokenizer = tokenizer
        vision = LFM3VisionGPUModel(store: store, ctx: context)
        audio = LFM3AudioEncoder(store: store)
    }

    func visual(_ image: (width: Int, height: Int, rgb: [UInt8])) throws -> Features {
        let p = LFM3ImagePreprocess.prepare(rgb: image.rgb, width: image.width, height: image.height)
        return (try vision.forward(pixels: p.pixels, height: p.gridHeight, width: p.gridWidth), p.tokens)
    }

    struct Input: Sendable {
        var visualStats: VisualCache.Stats?
        var times = [Double]()
        var info: NativeVideo.Info?
        var media: MediaFeatures? { spans.isEmpty ? nil : MediaFeatures(spans: spans) }
        var ids = [124894,124899,5922,207]
        var spans = [MediaFeatures.Span]()

        mutating func append(_ features: Features, marker: Int, wrapped: Bool = true) {
            if wrapped { ids.append(125009) }
            spans.append(.init(startRow: ids.count, rows: features.tokens, values: features.values))
            ids.append(contentsOf: repeatElement(marker, count: features.tokens))
            if wrapped { ids.append(125010) }
        }
    }

    // Match LFM3-Omni's _video_expansion. One outer span encloses timestamped
    // video pairs and bare audio spans. A separate question is outside it.
    private func encode(_ movie: sending NativeVideo, questionPCM: [Float]?, suffixCount: Int, limit: Int,
                        session: Data?, standalone: Bool = true, into input: inout Input) async throws -> NativeVideo.Info {
        // Keep two recordings in distinct user turns. The model can then
        // distinguish a follow-up WAV from a continuation of the soundtrack.
        let followUp = !movie.samples.isEmpty && questionPCM != nil
        let separator = followUp ? [124900,207,124899,5922,207] : []
        if standalone && !movie.samples.isEmpty && questionPCM == nil {
            input.ids = [124894,124899] + tokenizer.encode("system\nAnswer questions about the video using what you see and hear.")
                + [124900,207,124899,5922,207]
        }
        let timing = questionPCM == nil ? (movie.soundInterval.map { tokenizer.encode($0) } ?? []) : []
        let timestamps = movie.timestamps
        let labels = timestamps.map { tokenizer.encode(String(format: "<%.1f seconds>", $0)) }
        let audioCount = movie.samples.isEmpty ? 0 : LFM3AudioFrontend.tokenCount(samples: movie.samples.count)
        let ranges = movie.audioRanges(tokens: audioCount)
        // Reserve the reply, outer and per-pair vision markers, audio, and question first.
        let questionRows = questionPCM.map { LFM3AudioFrontend.tokenCount(samples: $0.count) + 2 } ?? 0
        let overhead = input.ids.count + suffixCount + 2 + labels.reduce(0) { $0 + $1.count + 2 }
            + separator.count + audioCount + questionRows
        let available = LFM3Session.supportedContext - (limit - 1) - overhead
        guard available >= movie.pairCount else { throw NativeVideo.Failure.insufficientContext }
        let grid = try LFM3ImagePreprocess.videoGrid(height: Int(movie.size.height), width: Int(movie.size.width),
            pairs: movie.pairCount, availableTokens: available, patchLimit: vision.patchLimit)
        // The child exclusively owns the AV asset. Keep the decoded PCM and
        // all model work on this executor, joining before pairing timestamps.
        let samples = movie.samples
        let preview = session == nil && audioCount == 0 && questionPCM == nil
            ? AsyncStream<NativeVideo.FramePair>.makeStream(bufferingPolicy: .bufferingOldest(1)) : nil
        async let decoded = movie.frames(width: grid.width, height: grid.height, preview: preview?.continuation)
        let patch = LFM3ImagePreprocess.patchSize
        let resident = audioCount == 0 ? try vision.prepareVideo(
            height: grid.height / patch, width: grid.width / patch) : nil
        defer { resident?.endResidency() }

        func speech(_ pcm: [Float]) throws -> Features {
            let f = frontend.extract(samples: pcm)
            let encoded = try audio.forward(features: f.data, melBins: LFM3AudioFrontend.melBins, frames: f.frames)
            guard encoded.tokens == LFM3AudioFrontend.tokenCount(samples: pcm.count),
                  encoded.values.count == encoded.tokens * hiddenSize else { throw NativeVideo.Failure.cannotDecodeAudio }
            return encoded
        }
        let question = try questionPCM.map(speech)
        let sound = audioCount > 0 ? try speech(samples).values : []
        func project(_ a: [UInt8], _ b: [UInt8]) throws -> Features {
            let pair = LFM3ImagePreprocess.packPair(a, b, height: grid.height, width: grid.width)
            let rows = try vision.forward(pixels: pair.pixels, height: pair.gridHeight, width: pair.gridWidth)
            return (rows, pair.tokens)
        }

        // Without audio to process, overlap one vision pass with decoding.
        // A late decoder failure can restart the movie with different pixels.
        var early: (NativeVideo.FramePair, Features)?
        if let preview {
            var iterator = preview.stream.makeAsyncIterator()
            if let pair = await iterator.next() {
                try Task.checkCancellation()
                early = (pair, try project(pair.first, pair.second))
            }
        }
        let frames = try await decoded
        try Task.checkCancellation()
        input.ids.append(125009)
        for i in labels.indices {
            try Task.checkCancellation()
            input.ids += labels[i]
            let a = frames.rgb[2 * i], b = frames.rgb[min(2 * i + 1, frames.rgb.count - 1)]
            let features = try cache.resolve(session, .pixels(a, b, width: grid.width, height: grid.height)) {
                if i == 0, frames.hardware, let (pair, rows) = early, pair.first == a, pair.second == b {
                    return rows
                }
                return try project(a, b)
            }
            early = nil
            input.append(features, marker: 125029)
            if !ranges[i].isEmpty {
                let d = hiddenSize
                let values = sound[(ranges[i].lowerBound * d)..<(ranges[i].upperBound * d)]
                input.append((Array(values), ranges[i].count), marker: 125031, wrapped: false)
            }
        }
        input.ids.append(125010)
        // Optional timing must never displace a frame or a reply token.
        if !timing.isEmpty, input.ids.count + timing.count + suffixCount + limit - 1 <= LFM3Session.supportedContext {
            input.ids += timing
        }
        input.ids += separator
        if let question { input.append(question, marker: 125031) }
        return NativeVideo.Info(hardwareDecoded: frames.hardware, width: grid.width, height: grid.height,
            timestamps: timestamps, soundtrackTokens: ranges.map(\.count), questionTokens: question?.tokens ?? 0)
    }

    private func still(_ data: Data, uploaded: Bool, session: Data?) throws -> Features {
        if uploaded {
            guard let source = CGImageSourceCreateWithData(data as CFData, nil),
                  let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                  let w = props[kCGImagePropertyPixelWidth] as? Int,
                  let h = props[kCGImagePropertyPixelHeight] as? Int,
                  w > 0, h > 0, w <= 32_000_000 / h else { throw ContinuousBatch.Failure.invalidRequest }
        }
        return try cache.resolve(session, .image(SHA256.hash(data: data))) {
            try visual(LFM3ImagePreprocess.decodeRGB(data))
        }
    }

    private func recording(_ data: Data) throws -> ([Float], Bool) {
        let (samples, rate, silent) = try LFM3AudioFrontend.decodeWAVWithSilence(data)
        guard !samples.isEmpty, rate > 0, Double(samples.count) / Double(rate) <= 20 else {
            throw ContinuousBatch.Failure.invalidRequest
        }
        return (LFM3AudioFrontend.resample(samples, from: rate, to: LFM3AudioFrontend.sampleRate), silent)
    }

    enum HistoryError: Error { case context }

    // Tokenize once, then insert features at their original message boundaries.
    // The caller supplies all history. No conversation state comes from the cache.
    func prepareChat(_ turn: Turn) async throws -> Input {
        guard let parts = turn.attachments, !parts.isEmpty else { throw ContinuousBatch.Failure.invalidRequest }
        let session = cache.budget > 0 ? try turn.cacheSession.map(cacheSessionID) : nil
        var offsets = [Int]()
        let text = turn.encode(tokenizer) { index, offset in
            while offsets.count < parts.count && parts[offsets.count].at == index {
                offsets.append(offset)
            }
        }.0
        let capacity = LFM3Session.supportedContext
        guard text.count < capacity, offsets.count == parts.count else { throw HistoryError.context }
        var input = Input(ids: [])
        var cursor = 0
        for (part, offset) in zip(parts, offsets) {
            try Task.checkCancellation()
            input.ids += text[cursor..<offset]
            cursor = offset
            if let image = part.image, let data = Data(base64Encoded: image) {
                input.append(try still(data, uploaded: true, session: session), marker: 125030)
            } else if let wave = part.wave, let data = Data(base64Encoded: wave) {
                let (mono, _) = try recording(data)
                let f = frontend.extract(samples: mono)
                let rows = try audio.forward(features: f.data, melBins: LFM3AudioFrontend.melBins, frames: f.frames)
                input.append(rows, marker: 125031)
            } else if let path = part.video {
                let movie = try await NativeVideo(path: path, soundtrack: part.soundtrack ?? true, uploaded: true)
                try Task.checkCancellation()
                // Do not inject the single-video system prompt over prior turns.
                _ = try await encode(movie, questionPCM: nil, suffixCount: text.count - cursor,
                                     limit: turn.limit, session: session, standalone: false, into: &input)
            } else {
                throw ContinuousBatch.Failure.invalidRequest
            }
            guard input.ids.count + text.count - cursor < capacity else { throw HistoryError.context }
        }
        input.ids += text[cursor...]
        return input
    }

    func prepare(_ request: MediaRequest, uploaded: Bool = false, transcription: Bool = false) async throws -> Input? {
        let session = cache.budget > 0 ? try request.cacheSession.map(cacheSessionID) : nil
        let limit = request.limit ?? 64
        let native = request.video != nil && request.frames == nil
        guard (1...1024).contains(limit), request.frames.map({ (2...4).contains($0) }) ?? true,
              request.soundtrack == nil || native || (request.frames != nil && request.soundtrack == false),
              request.video == nil || request.image == nil,
              request.video != nil || request.frames == nil,
              !request.prompt.isEmpty, request.prompt.utf8.count <= 32768 else {
            throw ContinuousBatch.Failure.invalidRequest
        }
        let suffix = tokenizer.encode(request.prompt) + [124900,207,124899,63514,207,124901,124902]
        var input = Input()
        var questionPCM: [Float]?
        func still(_ path: String) throws -> Features {
            try self.still(Data(contentsOf: URL(fileURLWithPath: path)), uploaded: uploaded, session: session)
        }
        if let wave = request.wave {
            let data = try Data(contentsOf: URL(fileURLWithPath: wave))
            let (mono, silent) = try recording(data)
            if transcription && silent { return nil }
            if native {
                questionPCM = mono
            } else if let path = request.image {
                let f = frontend.extract(samples: mono)
                let pair = try audio.forward(features: f.data, melBins: LFM3AudioFrontend.melBins, frames: f.frames) {
                    try still(path)
                }
                input.append(pair.audio, marker: 125031)
                input.append(pair.other, marker: 125030)
            } else {
                let f = frontend.extract(samples: mono)
                let encoded = try audio.forward(features: f.data, melBins: LFM3AudioFrontend.melBins, frames: f.frames)
                input.append(encoded, marker: 125031)
            }
        } else if let path = request.image {
            input.append(try still(path), marker: 125030)
        }
        if let path = request.video, let frames = request.frames {
            for (i, frame) in try await sampleFrames(path, count: frames, uploaded: uploaded).enumerated() {
                try Task.checkCancellation()
                input.ids += tokenizer.encode("Frame \(i + 1): ")
                let decoded = try LFM3ImagePreprocess.decodeRGB(frame.0)
                let features = try cache.resolve(session,
                    .pixels(decoded.rgb, width: decoded.width, height: decoded.height)) {
                    try visual(decoded)
                }
                input.append(features, marker: 125030)
                input.ids.append(207)
                input.times.append(frame.1)
            }
        } else if let path = request.video {
            let movie = try await NativeVideo(path: path, soundtrack: request.soundtrack ?? true, uploaded: uploaded)
            try Task.checkCancellation()
            input.times = movie.times.map(\.seconds)
            input.info = try await encode(movie, questionPCM: questionPCM, suffixCount: suffix.count,
                                           limit: limit, session: session, into: &input)
        }
        input.ids += suffix
        return input
    }

    fileprivate func run(_ requests: [MediaRequest], serial: Bool, model: LFM3GPUModel) async throws -> BatchReply {
        cache.beginBatch()
        let n = requests.count
        guard (1...4).contains(n) else { throw ContinuousBatch.Failure.invalidRequest }
        let batch = try ContinuousBatch(model: model, capacity: serial ? 1 : n,
                                        suppressing: [124899,125012,125015,125032])
        let start = DispatchTime.now().uptimeNanoseconds
        func ms() -> Double { Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6 }
        var lengths = [Int]()
        var tokenTimes = CommandLine.arguments.contains("--token-times") ? [[Double]](repeating: [], count: n) : nil
        var times = [[Double]](repeating: [], count: n)
        var info = [NativeVideo.Info?](repeating: nil, count: n)
        for (index, request) in requests.enumerated() {
            guard let input = try await prepare(request) else { throw ContinuousBatch.Failure.invalidRequest }
            let limit = request.limit ?? 64
            times[index] = input.times
            info[index] = input.info
            lengths.append(input.ids.count)
            try batch.submit(id: index, prompt: input.ids, limit: limit,
                             media: input.media)
        }
        let prepared = ms()
        var output = [[Int]](repeating: [], count: n)
        var first = [Double?](repeating: nil, count: n)
        var end = [Double](repeating: 0, count: n)
        var maxActive = 0
        while !batch.isEmpty {
            let events = try batch.step()
            let elapsed = ms()
            for event in events {
                if let token = event.token {
                    if first[event.id] == nil { first[event.id] = elapsed }
                    output[event.id].append(token)
                    tokenTimes?[event.id].append(elapsed)
                }
                if event.finished { end[event.id] = elapsed }
            }
            maxActive = max(maxActive, batch.activeCount)
            if n == 1 && batch.activeCount == 1 {
                try batch.finishSingle { id in
                    output[0].append(id)
                    tokenTimes?[0].append(ms())
                }
                end[0] = ms()
            }
        }
        return BatchReply(text: try output.map(tokenizer.decode), inputLengths: lengths, generated: output,
                          sampleTimes: times, videoInfo: info.contains(where: { $0 != nil }) ? info : nil,
                          tokenTimesMS: tokenTimes,
                          preparedMS: prepared, firstTokenMS: first, completedMS: end,
                          maxActive: maxActive, peakMB: measuredPeakMB(),
                          visualCache: cache.budget > 0 ? cache.stats : nil)
    }
}

private func cacheSessionID(_ value: String) throws -> Data {
    guard (1...128).contains(value.utf8.count) else { throw ContinuousBatch.Failure.invalidRequest }
    return Data(value.utf8)
}

func mediaCacheBudget() throws -> Int {
    let flags = CommandLine.arguments.dropFirst(2).filter { $0.hasPrefix("--media-cache-mib") }
    var mib = 0
    if let flag = flags.first {
        let prefix = "--media-cache-mib="
        guard flags.count == 1, flag.hasPrefix(prefix),
              let size = Int(flag.dropFirst(prefix.count)), (0...64).contains(size)
            else { throw ContinuousBatch.Failure.invalidRequest }
        mib = size
    }
    return mib * 1024 * 1024
}

// Keep the main queue available to receive pressure events between batches.
private func nextBatchLine() async -> String? {
    await withCheckedContinuation { continuation in
        DispatchQueue.global().async { continuation.resume(returning: readLine()) }
    }
}

@MainActor func runMediaBatch(serial: Bool) async throws {
    let budget = try mediaCacheBudget()
    let store = try OllamaModel(name: "lfm3-omni:latest")
    async let vocabulary = OmniTokenizer(store: store, decoding: true)
    let context = try MetalContext()
    let model = try LFM3GPUModel(leanFrom: store, ctx: context)
    let tokenizer = try await vocabulary
    let encoders = MediaResidency<MediaEncoder>()
    let decoder = JSONDecoder()
    while let line = await nextBatchLine() {
        let bytes = Data(line.utf8)
        if budget > 0, line.first(where: { !$0.isWhitespace }) == "{" {
            let command = try decoder.decode([String: String].self, from: bytes)
            guard command.count == 1, let session = command["clearMediaCache"] else {
                throw ContinuousBatch.Failure.invalidRequest
            }
            let key = try cacheSessionID(session)
            encoders.current?.cache.clear(key)
            try FileHandle.standardOutput.write(contentsOf: Data("{\"cleared\":true}\n".utf8))
            continue
        }
        let requests = try decoder.decode([MediaRequest].self, from: bytes)
        let runner = encoders.acquire {
            MediaEncoder(store: store, context: context, hiddenSize: model.config.hiddenSize,
                         tokenizer: tokenizer, cacheBytes: budget)
        }
        let reply = try await runner.run(requests, serial: serial, model: model)
        var data = try JSONEncoder().encode(reply)
        data.append(10)
        try FileHandle.standardOutput.write(contentsOf: data)
    }
}

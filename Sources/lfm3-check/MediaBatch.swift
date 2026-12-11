import AVFoundation
import Foundation
import MetalEngine

private struct MediaRequest: Decodable {
    let prompt: String
    let image: String?
    let wave: String?
    let video: String?
    let frames: Int?
    let limit: Int?
}

private struct BatchReply: Encodable {
    let text: [String]
    let inputLengths: [Int]
    let generated: [[Int]]
    let sampleTimes: [[Double]]
    let tokenTimesMS: [[Double]]?
    let preparedMS: Double
    let firstTokenMS: [Double?]
    let completedMS: [Double]
    let maxActive: Int
    let peakMB: Double?
}

/// Sample the middle of each equal time interval. This is an ordered series
/// of still images, without the movie soundtrack or a temporal encoder.
private func sampleFrames(_ path: String, count: Int) async throws -> [(CGImage, Double)] {
    let asset = AVURLAsset(url: URL(fileURLWithPath: path))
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
private final class MediaRunner {
    typealias Features = (values: [Float], tokens: Int)
    let tokenizer: OmniTokenizer
    let model: LFM3GPUModel
    let vision: LFM3VisionGPUModel
    let audio: LFM3AudioEncoder
    let frontend = LFM3AudioFrontend()

    init() throws {
        let store = try OllamaModel(name: "lfm3-omni:latest")
        let context = try MetalContext()
        tokenizer = try OmniTokenizer(store: store, decoding: true)
        model = try LFM3GPUModel(leanFrom: store, ctx: context)
        vision = LFM3VisionGPUModel(store: store, ctx: context)
        audio = LFM3AudioEncoder(store: store)
    }

    func visual(_ image: (width: Int, height: Int, rgb: [UInt8])) throws -> Features {
        let p = LFM3ImagePreprocess.prepare(rgb: image.rgb, width: image.width, height: image.height)
        return (try vision.forward(pixels: p.pixels, height: p.gridHeight, width: p.gridWidth), p.tokens)
    }

    func run(_ requests: [MediaRequest], serial: Bool) async throws -> BatchReply {
        let n = requests.count
        guard (1...4).contains(n) else { throw ContinuousBatch.Failure.invalidRequest }
        let batch = try ContinuousBatch(model: model, capacity: serial ? 1 : n,
                                        suppressing: [124899,125012,125015,125032])
        let start = DispatchTime.now().uptimeNanoseconds
        func ms() -> Double { Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6 }
        var lengths = [Int]()
        var tokenTimes = CommandLine.arguments.contains("--token-times") ? [[Double]](repeating: [], count: n) : nil
        var times = [[Double]](repeating: [], count: n)
        for (index, request) in requests.enumerated() {
            let limit = request.limit ?? 64
            let frames = request.frames ?? 2
            guard (1...1024).contains(limit), (2...4).contains(frames),
                  request.video == nil || request.image == nil,
                  request.video != nil || request.frames == nil,
                  !request.prompt.isEmpty, request.prompt.utf8.count <= 32768 else {
                throw ContinuousBatch.Failure.invalidRequest
            }
            var ids = [124894,124899,5922,207]
            var spans = [MediaFeatures.Span]()
            func append(_ features: Features, marker: Int) {
                ids.append(125009)
                spans.append(.init(startRow: ids.count, rows: features.tokens, values: features.values))
                ids.append(contentsOf: repeatElement(marker, count: features.tokens))
                ids.append(125010)
            }
            func still(_ path: String) throws -> Features {
                try visual(LFM3ImagePreprocess.decodeRGB(Data(contentsOf: URL(fileURLWithPath: path))))
            }
            if let wave = request.wave {
                let data = try Data(contentsOf: URL(fileURLWithPath: wave))
                let (samples, rate, _) = try LFM3AudioFrontend.decodeWAVWithSilence(data)
                guard !samples.isEmpty, rate > 0, Double(samples.count) / Double(rate) <= 20 else {
                    throw ContinuousBatch.Failure.invalidRequest
                }
                let mono = LFM3AudioFrontend.resample(samples, from: rate, to: LFM3AudioFrontend.sampleRate)
                let f = frontend.extract(samples: mono)
                if let path = request.image {
                    let pair = try audio.forward(features: f.data, melBins: LFM3AudioFrontend.melBins, frames: f.frames) {
                        try still(path)
                    }
                    append(pair.audio, marker: 125031)
                    append(pair.other, marker: 125030)
                } else {
                    append(try audio.forward(features: f.data, melBins: LFM3AudioFrontend.melBins, frames: f.frames), marker: 125031)
                }
            } else if let path = request.image {
                append(try still(path), marker: 125030)
            }
            if let path = request.video {
                for (i, frame) in try await sampleFrames(path, count: frames).enumerated() {
                    ids += tokenizer.encode("Frame \(i + 1): ")
                    append(try visual(LFM3ImagePreprocess.decodeRGB(frame.0)), marker: 125030)
                    ids.append(207)
                    times[index].append(frame.1)
                }
            }
            ids += tokenizer.encode(request.prompt)
            ids += [124900,207,124899,63514,207,124901,124902]
            lengths.append(ids.count)
            try batch.submit(id: index, prompt: ids, limit: limit,
                             media: spans.isEmpty ? nil : MediaFeatures(spans: spans))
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
        }
        return BatchReply(text: try output.map(tokenizer.decode), inputLengths: lengths, generated: output,
                          sampleTimes: times, tokenTimesMS: tokenTimes,
                          preparedMS: prepared, firstTokenMS: first, completedMS: end,
                          maxActive: maxActive, peakMB: measuredPeakMB())
    }
}

@MainActor func runMediaBatch(serial: Bool) async throws {
    let runner = try MediaRunner()
    while let line = readLine() {
        let requests = try JSONDecoder().decode([MediaRequest].self, from: Data(line.utf8))
        let reply = try await runner.run(requests, serial: serial)
        var data = try JSONEncoder().encode(reply)
        data.append(10)
        try FileHandle.standardOutput.write(contentsOf: data)
    }
}

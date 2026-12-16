// Run from the repo root with a new output directory. No network or media tools.
import AVFoundation
import Foundation

let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let fixtures = root.appendingPathComponent("evals/m5-air/repro/fixtures")
let out = URL(fileURLWithPath: CommandLine.arguments[1])
try FileManager.default.createDirectory(at: out, withIntermediateDirectories: false)
let source = AVURLAsset(url: fixtures.appendingPathComponent("red-blue.mp4"))
let voice = AVURLAsset(url: fixtures.appendingPathComponent("fox396.wav"))
let video = try await source.loadTracks(withMediaType: .video)[0]
let audio = try await voice.loadTracks(withMediaType: .audio)[0]

// The second movie has seven sampled frames and half a second of leading silence.
for (name, duration, delay) in [("full", 4.0, 0.0), ("odd", 3.5, 0.5)] {
    let composition = AVMutableComposition()
    let v = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)!
    let a = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)!
    func time(_ s: Double) -> CMTime { CMTime(seconds: s, preferredTimescale: 600) }
    try v.insertTimeRange(CMTimeRange(start: .zero, duration: time(duration)), of: video, at: .zero)
    let length = min(duration - delay, try await audio.load(.timeRange).duration.seconds)
    try a.insertTimeRange(CMTimeRange(start: .zero, duration: time(length)), of: audio, at: time(delay))
    let writer = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetHighestQuality)!
    try await writer.export(to: out.appendingPathComponent(name + ".mp4"), as: .mp4)
}

typealias Request = [String: Any]

// Generate both codecs from the same audiovisual content. Check the encoded
// formats directly so an export preset change cannot silently drop coverage.
func codec(_ track: AVAssetTrack) async throws -> CMVideoCodecType {
    let formats = try await track.load(.formatDescriptions)
    return CMFormatDescriptionGetMediaSubType(formats[0])
}
let original = AVURLAsset(url: out.appendingPathComponent("full.mp4"))
let track = try await original.loadTracks(withMediaType: .video)[0]
let originalCodec = try await codec(track)
precondition(originalCodec == kCMVideoCodecType_H264)
let hdURL = out.appendingPathComponent("hevc.mp4")
let size = try await track.load(.naturalSize)
var layer = AVVideoCompositionLayerInstruction.Configuration(assetTrack: track)
layer.setTransform(CGAffineTransform(scaleX: 1920 / size.width, y: 1080 / size.height), at: .zero)
let instruction = AVVideoCompositionInstruction(configuration: .init(
    layerInstructions: [AVVideoCompositionLayerInstruction(configuration: layer)],
    timeRange: CMTimeRange(start: .zero, duration: try await original.load(.duration))))
let hd = AVAssetExportSession(asset: original, presetName: AVAssetExportPresetHEVCHighestQuality)!
hd.videoComposition = AVVideoComposition(configuration: .init(
    frameDuration: CMTime(value: 1, timescale: 24), instructions: [instruction],
    renderSize: CGSize(width: 1920, height: 1080)))
try await hd.export(to: hdURL, as: .mp4)
let hevcTrack = try await AVURLAsset(url: hdURL).loadTracks(withMediaType: .video)[0]
let hdCodec = try await codec(hevcTrack)
precondition(hdCodec == kCMVideoCodecType_HEVC)

// Generate the original synthetic end-color question without a recording.
let wav = out.appendingPathComponent("end.wav")
let say = Process()
say.executableURL = URL(fileURLWithPath: "/usr/bin/say")
say.arguments = ["-v", "Samantha", "-o", wav.path, "--data-format=LEI16@16000",
                 "What color is the background at the end of this video?"]
try say.run()
say.waitUntilExit()
precondition(say.terminationStatus == 0)

// The timed panel reuses the codec and narration fixtures above. Move the
// same utterance between two halves of an otherwise identical 20 s movie.
// The question and the first and last frames cannot identify the answer.
do {
    for (label, offset) in [("early", 3), ("late", 13)] {
        let composition = AVMutableComposition()
        let v = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)!
        let a = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)!
        func seconds(_ n: Int) -> CMTime { CMTime(value: Int64(n), timescale: 1) }
        for i in 0..<10 {
            let segment = CMTimeRange(start: seconds(i < 5 ? 0 : 2), duration: seconds(2))
            try v.insertTimeRange(segment, of: video, at: seconds(i * 2))
        }
        let speech = try await audio.load(.timeRange)
        try a.insertTimeRange(speech, of: audio, at: seconds(offset))
        let url = out.appendingPathComponent(label + ".mp4")
        let writer = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetHighestQuality)!
        try await writer.export(to: url, as: .mp4)
        let movie = AVURLAsset(url: url)
        let duration = try await movie.load(.duration)
        let encoded = try await movie.loadTracks(withMediaType: .audio)[0].load(.timeRange)
        precondition(abs(duration.seconds - 20) < 0.05)
        // AAC export can pad the leading gap with silence. Validate the
        // decoded speech position as well as the end of the track.
        precondition(abs(encoded.end.seconds - Double(offset) - speech.duration.seconds) < 0.05)
        let reader = try AVAssetReader(asset: movie)
        let audioTrack = try await movie.loadTracks(withMediaType: .audio)[0]
        let output = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false
        ])
        reader.add(output)
        guard reader.startReading() else { throw reader.error! }
        var active = [Double]()
        while let buffer = output.copyNextSampleBuffer() {
            let bytes = buffer.dataBuffer!
            var samples = [Int16](repeating: 0, count: CMBlockBufferGetDataLength(bytes) / 2)
            let status = samples.withUnsafeMutableBytes {
                CMBlockBufferCopyDataBytes(bytes, atOffset: 0, dataLength: $0.count, destination: $0.baseAddress!)
            }
            precondition(status == noErr)
            if samples.contains(where: { $0.magnitude > 500 }) {
                active.append(buffer.outputPresentationTimeStamp.seconds)
            }
        }
        precondition(reader.status == .completed && !active.isEmpty &&
                     active.allSatisfy { abs($0 - Double(offset + 2)) < 2.2 })
    }
    if CommandLine.arguments.dropFirst(2).first == "--fixtures-only" { exit(0) }
}

let cases = root.appendingPathComponent("evals/m5-air/repro/cases/video.json")
var legacy = try JSONSerialization.jsonObject(with: Data(contentsOf: cases)) as! [Request]
for i in legacy.indices { legacy[i]["video"] = fixtures.appendingPathComponent(legacy[i]["video"] as! String).path }
let native = legacy.map { $0.filter { $0.key != "frames" } }
let full: Request = ["video": out.appendingPathComponent("full.mp4").path,
                     "prompt": "Transcribe the speech exactly.", "limit": 30]
var muted = full
muted["soundtrack"] = false
var odd = full
odd["video"] = out.appendingPathComponent("odd.mp4").path
var question = full
question["wave"] = fixtures.appendingPathComponent("ask-count.wav").path
question["prompt"] = "Answer the spoken question."
var mutedQuestion = question
mutedQuestion["soundtrack"] = false

let hdOrder: Request = ["video": hdURL.path, "limit": 25,
                        "prompt": "What colors appear in the background, in order? Answer briefly."]
let spoken: Request = ["video": full["video"]!, "wave": wav.path, "limit": 24,
                       "prompt": "Answer the final spoken question using the video. Give only the answer."]
var spokenMuted = spoken
spokenMuted["soundtrack"] = false
let typed: Request = ["video": full["video"]!, "limit": 30,
                      "prompt": "What color is the background at the end of this video? Answer with only the color."]

let timed: [[Request]] = ["early", "late"].map { name in
    [["video": out.appendingPathComponent(name + ".mp4").path, "limit": 24,
      "prompt": "What color is the background while the person speaks? Answer with only the color."]]
}
var input = Data()
for row in [native, legacy, [full, muted, question, mutedQuestion], [odd], [hdOrder], [spoken], [spokenMuted], [typed]] + timed {
    input.append(try JSONSerialization.data(withJSONObject: row))
    input.append(10)
}
try input.write(to: out.appendingPathComponent("requests.jsonl"))
let process = Process(), stdinPipe = Pipe(), stdoutPipe = Pipe()
process.executableURL = root.appendingPathComponent(".build/release/lfm3-check")
process.arguments = ["--media-batch"]
process.standardInput = stdinPipe
process.standardOutput = stdoutPipe
try process.run()
try stdinPipe.fileHandleForWriting.write(contentsOf: input)
try stdinPipe.fileHandleForWriting.close()
let output = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
process.waitUntilExit()
try output.write(to: out.appendingPathComponent("responses.jsonl"))
precondition(process.terminationStatus == 0)

struct Reply: Decodable {
    struct Info: Decodable {
        let hardwareDecoded: Bool
        let timestamps: [Double]
        let soundtrackTokens: [Int]
        let questionTokens: Int
    }
    let text: [String]
    let videoInfo: [Info?]?
    let sampleTimes: [[Double]]
}
let replies = try output.split(separator: 10).map { try JSONDecoder().decode(Reply.self, from: Data($0)) }
precondition(replies.count == 10)
for row in replies.prefix(2) { precondition(row.text == ["Red", "Blue", "Blue", "Red"]) }
precondition(replies[1].videoInfo == nil && replies[1].sampleTimes.allSatisfy { $0 == [1, 3] })
let times = replies[0].sampleTimes[0]
precondition(times == [0, 7, 13, 20, 27, 34, 40, 47].map { Double($0) / 12 })
let info = replies[2].videoInfo!.compactMap { $0 }
precondition(info.count == 4 && info.allSatisfy(\.hardwareDecoded))
precondition(info[0].soundtrackTokens == [14, 14, 14, 8] && info[2].soundtrackTokens == info[0].soundtrackTokens)
precondition(info[1].soundtrackTokens == [0, 0, 0, 0] && info[3].soundtrackTokens == info[1].soundtrackTokens)
precondition(info[2].questionTokens > 0 && info[2].questionTokens == info[3].questionTokens)
precondition(replies[2].text[0] == "The quick brown fox jumps over the lazy dog.")
let tail = replies[3].videoInfo![0]!
precondition(tail.soundtrackTokens == [15, 13, 15, 1] && replies[3].sampleTimes[0].count == 7)
precondition(tail.timestamps.last == replies[3].sampleTimes[0].last)
let hevc = replies[4].videoInfo![0]!
precondition(hevc.hardwareDecoded && hevc.soundtrackTokens.reduce(0, +) > 0)
let colors = replies[4].text[0].lowercased().split { !$0.isLetter }
precondition(colors.filter { ["red", "blue"].contains($0) } == ["red", "blue"])

let withAudio = replies[5].videoInfo![0]!
let withoutAudio = replies[6].videoInfo![0]!
precondition(withAudio.questionTokens > 0 && withAudio.questionTokens == withoutAudio.questionTokens)
precondition(withAudio.soundtrackTokens == info[0].soundtrackTokens)
precondition(withoutAudio.soundtrackTokens == info[1].soundtrackTokens)
var accuracy = [String: Bool]()
for (label, reply) in zip(["spoken", "spokenMuted", "typed"], replies[5...7]) {
    let answer = reply.text[0]
    accuracy[label] = answer.lowercased().split { !$0.isLetter } == ["blue"]
    print("End color (\(label)) expected Blue, received \(answer)")
}
try JSONEncoder().encode(accuracy).write(to: out.appendingPathComponent("accuracy.json"))
precondition(accuracy.count == 3 && accuracy.values.allSatisfy { $0 })
for (reply, expected) in zip(replies.suffix(2), ["red", "blue"]) {
    let timing = reply.videoInfo![0]!
    precondition(timing.hardwareDecoded && timing.timestamps.count == 20 && timing.questionTokens == 0)
    precondition(timing.soundtrackTokens.reduce(0, +) > 0)
    precondition(reply.text[0].lowercased().split { !$0.isLetter }.map(String.init) == [expected])
}
print("Moving the narration between the two scenes changed the answer from red to blue")
print("Native and legacy order, hardware H.264 and HEVC, AAC transcript, offset, odd tail and independent WAV routing passed")

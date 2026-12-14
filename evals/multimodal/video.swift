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

var input = Data()
for row in [native, legacy, [full, muted, question, mutedQuestion], [odd]] {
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
precondition(replies.count == 4)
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
print("Native and legacy order, hardware H.264, AAC transcript, offset, odd tail and independent WAV routing passed")

// Create two copies of the exact video bitstream. Change only audio or
// presentation duration so a content hit must still rebuild the prompt.
import AVFoundation
import Foundation

let root = URL(fileURLWithPath: CommandLine.arguments[1])
let movie = AVURLAsset(url: root.appendingPathComponent("full.mp4"))
let visual = try await movie.loadTracks(withMediaType: .video)[0]
let source = AVURLAsset(url: URL(fileURLWithPath: CommandLine.arguments[2]))
let sound = try await source.loadTracks(withMediaType: .audio)[0]
for (name, scale) in [("retimed", 1.06), ("replaced", 1.0)] {
    let composition = AVMutableComposition()
    let v = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)!
    let range = try await visual.load(.timeRange)
    try v.insertTimeRange(range, of: visual, at: .zero)
    if scale != 1 {
        v.scaleTimeRange(range, toDuration: CMTimeMultiplyByFloat64(range.duration, multiplier: scale))
    } else {
        let a = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)!
        try a.insertTimeRange(try await sound.load(.timeRange), of: sound, at: .zero)
    }
    let writer = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetPassthrough)!
    try await writer.export(to: root.appendingPathComponent(name + ".mov"), as: .mov)
}

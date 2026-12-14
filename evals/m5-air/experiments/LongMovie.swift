import AVFoundation
import Foundation
let clip = AVURLAsset(url: URL(fileURLWithPath: CommandLine.arguments[1]))
let dest = URL(fileURLWithPath: CommandLine.arguments[2])
let comp = AVMutableComposition()
for kind in [AVMediaType.video,.audio] {
    let stream = try await clip.loadTracks(withMediaType: kind)[0]
    let range = try await stream.load(.timeRange)
    let track = comp.addMutableTrack(withMediaType: kind, preferredTrackID: kCMPersistentTrackID_Invalid)!
    for i in 0..<5 {
        try track.insertTimeRange(range, of: stream, at: CMTime(seconds: 4*Double(i), preferredTimescale: 600))
    }
}
let export = AVAssetExportSession(asset: comp,presetName: AVAssetExportPresetPassthrough)!
try await export.export(to:dest,as:.mp4)

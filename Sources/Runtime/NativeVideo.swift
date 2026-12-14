import AVFoundation
import CoreImage
import MetalEngine
import VideoToolbox

/// All clocks are relative to the movie timeline, including audio edit lists.
/// Frame indices are selected in presentation order, never compressed decode order.
struct NativeVideo {
    enum Failure: Error {
        case missingVideo, invalidTimeline, cannotReadTrack, cannotDecodeVideo, cannotDecodeAudio
        case soundtrackExceeds192Seconds, insufficientContext
    }

    struct Info: Encodable {
        let hardwareDecoded: Bool
        let width: Int
        let height: Int
        let timestamps: [Double]
        let soundtrackTokens: [Int]
        let questionTokens: Int
    }

    let asset: AVURLAsset
    let track: AVAssetTrack
    let transform: CGAffineTransform
    let size: CGSize
    let times: [CMTime]
    let samples: [Float]

    var pairCount: Int { (times.count + 1) / 2 }
    var timestamps: [Double] {
        (0..<pairCount).map { i in
            (times[2 * i].seconds + times[min(2 * i + 1, times.count - 1)].seconds) / 2
        }
    }

    func audioRanges(tokens: Int) -> [Range<Int>] {
        let stride = Double(LFM3AudioFrontend.hopLength * LFM3AudioFrontend.encoderStride)
            / Double(LFM3AudioFrontend.sampleRate)
        var start = 0
        return (1...pairCount).map { next in
            let end = next == pairCount ? tokens
                : min(tokens, Int((times[2 * next].seconds / stride).rounded(.toNearestOrEven)))
            defer { start = end }
            return start..<end
        }
    }

    init(path: String, soundtrack: Bool, uploaded: Bool = false) async throws {
        var options: [String: Any] = [AVURLAssetPreferPreciseDurationAndTimingKey: true]
        if uploaded { options[AVURLAssetReferenceRestrictionsKey] = AVAssetReferenceRestrictions.forbidAll.rawValue }
        let asset = AVURLAsset(url: URL(fileURLWithPath: path), options: options)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw Failure.missingVideo }
        let (size, transform, range) = try await track.load(.naturalSize, .preferredTransform, .timeRange)
        let duration = range.duration.seconds
        let bounds = CGRect(origin: .zero, size: size).applying(transform)
        guard duration.isFinite, duration > 0, bounds.width >= 1, bounds.height >= 1,
              bounds.width <= 32768, bounds.height <= 32768 else { throw Failure.invalidTimeline }
        self.asset = asset
        self.track = track
        self.transform = transform
        self.size = bounds.size
        if soundtrack, let audio = try await asset.loadTracks(withMediaType: .audio).first {
            // The audio downsampler currently materializes the entire convolution.
            // Fail explicitly beyond the 384-frame / 2 fps full-rate window.
            let end = try await audio.load(.timeRange).end.seconds
            guard end.isFinite, end > 0 else { throw Failure.invalidTimeline }
            guard end <= 192 else { throw Failure.soundtrackExceeds192Seconds }
            samples = try Self.audio(asset, track: audio)
        } else {
            samples = []
        }

        var pts = [CMTime]()
        try Self.read(asset, track: track) { sample in
            let time = sample.outputPresentationTimeStamp
            if time.isNumeric, time >= .zero, range.containsTime(time) { pts.append(time) }
        }
        pts.sort()
        guard !pts.isEmpty else { throw Failure.invalidTimeline }
        let count = min(pts.count, max(4, Int(min(384, duration * 2))))
        times = (0..<count).map { i in
            let pos = Double(i) * Double(pts.count - 1) / Double(max(1, count - 1))
            return pts[Int(pos.rounded(.toNearestOrEven))]
        }
    }

    private static func read(_ asset: AVAsset, track: AVAssetTrack, settings: [String: Any]? = nil,
                             consume: (CMSampleBuffer) throws -> Void) throws {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw Failure.cannotReadTrack }
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? Failure.cannotReadTrack }
        defer { if reader.status == .reading { reader.cancelReading() } }
        while let sample = output.copyNextSampleBuffer() {
            // Edit-list boundaries can be empty marker buffers with a valid PTS.
            if sample.numSamples > 0 { try autoreleasepool { try consume(sample) } }
        }
        guard reader.status == .completed else { throw reader.error ?? Failure.cannotReadTrack }
    }

    private static func audio(_ asset: AVAsset, track: AVAssetTrack) throws -> [Float] {
        let rate = LFM3AudioFrontend.sampleRate
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: rate, AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false
        ]
        var pcm = [Float]()
        try read(asset, track: track, settings: settings) { sample in
            guard let data = sample.dataBuffer, sample.outputPresentationTimeStamp.isNumeric else {
                throw Failure.cannotDecodeAudio
            }
            let position = CMTimeConvertScale(sample.outputPresentationTimeStamp, timescale: Int32(rate),
                                              method: .roundHalfAwayFromZero).value
            let n = sample.numSamples
            guard position <= 192 * rate, n <= 192 * rate, position + Int64(n) <= 192 * rate else {
                throw Failure.soundtrackExceeds192Seconds
            }
            guard position > -n else { return }
            let offset = Int(position), start = max(0, offset), end = offset + n
            if end > pcm.count { pcm.append(contentsOf: repeatElement(0, count: end - pcm.count)) }
            let bytes = MemoryLayout<Float>.stride
            let status = pcm.withUnsafeMutableBytes { dst in
                CMBlockBufferCopyDataBytes(data, atOffset: (start - offset) * bytes, dataLength: (end - start) * bytes,
                                           destination: dst.baseAddress!.advanced(by: start * bytes))
            }
            guard status == noErr else { throw Failure.cannotDecodeAudio }
        }
        guard !pcm.isEmpty, pcm.allSatisfy(\.isFinite) else { throw Failure.cannotDecodeAudio }
        return pcm
    }

    @MainActor func frames(width: Int, height: Int) async throws -> (rgb: [[UInt8]], hardware: Bool) {
        func resize(_ image: CGImage) throws -> [UInt8] {
            let rgb = try LFM3ImagePreprocess.decodeRGB(image)
            return LFM3ImagePreprocess.resizeBicubic(rgb.rgb, width: rgb.width, height: rgb.height,
                                                    targetWidth: width, targetHeight: height)
        }
        do {
            return (try hardwareFrames(resize: resize), true)
        } catch Failure.cannotDecodeVideo {
            // Unsupported codecs or stream changes. Never report unverified acceleration.
            let generator = AVAssetImageGenerator(asset: asset)
            generator.appliesPreferredTrackTransform = true
            generator.requestedTimeToleranceAfter = .zero
            generator.requestedTimeToleranceBefore = .zero
            var rgb = [[UInt8]]()
            for time in times {
                let (image, _) = try await generator.image(at: time)
                rgb.append(try resize(image))
            }
            return (rgb, false)
        }
    }

    // Without asynchronous or temporal processing, the callback runs before
    // DecodeFrame returns. Keep only the current frame at source resolution.
    private final class Output: @unchecked Sendable {
        var image: CVPixelBuffer?
    }

    private func hardwareFrames(resize: (CGImage) throws -> [UInt8]) throws -> [[UInt8]] {
        let wanted = Set(times.map(\.seconds))
        var result = [Double: [UInt8]]()
        let context = CIContext(options: [.cacheIntermediates: false])
        var session: VTDecompressionSession?
        defer { if let session { VTDecompressionSessionInvalidate(session) } }
        try Self.read(asset, track: track) { sample in
            if session == nil {
                let spec = [kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: true] as CFDictionary
                guard let format = sample.formatDescription,
                      VTDecompressionSessionCreate(allocator: nil, formatDescription: format,
                          decoderSpecification: spec, imageBufferAttributes: nil, outputCallback: nil,
                          decompressionSessionOut: &session) == noErr else { throw Failure.cannotDecodeVideo }
            }
            guard let session else { throw Failure.cannotDecodeVideo }
            let pts = sample.outputPresentationTimeStamp.seconds
            let needed = wanted.contains(pts)
            let output = Output()
            let status = VTDecompressionSessionDecodeFrame(session, sampleBuffer: sample,
                flags: needed ? [] : [._DoNotOutputFrame], infoFlagsOut: nil) { status, _, image, _, _ in
                if status == noErr { output.image = image }
            }
            guard status == noErr else { throw Failure.cannotDecodeVideo }
            guard needed else { return }
            guard let buffer = output.image else { throw Failure.cannotDecodeVideo }
            // Track transforms use top-left coordinates. Core Image uses bottom-left.
            let flip = CGAffineTransform(scaleX: 1, y: -1)
            let ci = CIImage(cvPixelBuffer: buffer).transformed(by: flip.concatenating(transform).concatenating(flip))
            guard let image = context.createCGImage(ci, from: ci.extent) else { throw Failure.cannotDecodeVideo }
            result[pts] = try resize(image)
        }
        guard let session, result.count == wanted.count else { throw Failure.cannotDecodeVideo }
        var hardware: CFTypeRef?
        let status = withUnsafeMutablePointer(to: &hardware) {
            VTSessionCopyProperty(session, key: kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
                                  allocator: nil, valueOut: $0)
        }
        guard status == noErr, hardware as? Bool == true else { throw Failure.cannotDecodeVideo }
        return times.map { result[$0.seconds]! }
    }
}

import AVFAudio
import SoundAnalysis

/// Optional local negative screen for transcription only. A missing or
/// incomplete classification must not be interpreted as "no speech".
public enum SpeechScreen {
    // A final timestamp alone cannot show that the start or middle was analyzed.
    // Fail open if the classifier skips a region or returns an invalid score.
    struct Coverage {
        private var end = 0.0
        private var peak = 0.0
        private var valid = true

        mutating func observe(start: Double, end next: Double, confidence: Double?) {
            guard let confidence, (0...1).contains(confidence),
                  start.isFinite, next.isFinite, next > start, start <= end else {
                valid = false
                return
            }
            end = max(end, next)
            peak = max(peak, confidence)
        }

        func score(through duration: Double) -> Double? {
            valid && duration > 0 && end >= duration ? peak : nil
        }
    }

    private final class Observer: NSObject, SNResultsObserving {
        let done = DispatchSemaphore(value: 0)
        var coverage = Coverage()
        var complete = false

        func request(_ request: SNRequest, didProduce result: SNResult) {
            guard let sound = result as? SNClassificationResult else { return }
            coverage.observe(start: sound.timeRange.start.seconds, end: sound.timeRange.end.seconds,
                             confidence: sound.classification(forIdentifier: "speech")?.confidence)
        }

        func requestDidComplete(_ request: SNRequest) {
            complete = true
            done.signal()
        }

        func request(_ request: SNRequest, didFailWithError error: Error) {
            done.signal()
        }
    }

    /// A heuristic for opt-in transcription. Unknown scores pass through.
    /// The threshold separates our local calibration clips, including quiet
    /// and noise-masked speech. It is not a calibrated probability.
    public static func likelyNonSpeech(_ samples: [Float]) -> Bool {
        guard let confidence = peakSpeechConfidence(samples) else { return false }
        return confidence < 0.35
    }

    /// 16 kHz mono PCM. Keep short, empty, cancelled and very long inputs
    /// on the ordinary path. Only the observer touches results until done.
    public static func peakSpeechConfidence(_ samples: [Float]) -> Double? {
        let rate = 16000, window = rate / 2, hop = window / 2
        guard (window...rate*60).contains(samples.count),
              samples.contains(where: { $0 != 0 }),
              let format = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1),
              let request = try? SNClassifySoundRequest(classifierIdentifier: .version1) else { return nil }
        let count = ((samples.count + hop - 1) / hop) * hop + window
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)),
              let data = buffer.floatChannelData?[0] else { return nil }
        buffer.frameLength = AVAudioFrameCount(count)
        samples.withUnsafeBufferPointer { data.update(from: $0.baseAddress!, count: samples.count) }
        data.advanced(by: samples.count).update(repeating: 0, count: count - samples.count)
        request.windowDuration = CMTime(value: Int64(window), timescale: Int32(rate))
        request.overlapFactor = 0.5
        let observer = Observer()
        let analyzer = SNAudioStreamAnalyzer(format: format)
        do { try analyzer.add(request, withObserver: observer) } catch { return nil }
        analyzer.analyze(buffer, atAudioFramePosition: 0)
        analyzer.completeAnalysis()
        guard observer.done.wait(timeout: .now() + 3) == .success, observer.complete else { return nil }
        return observer.coverage.score(through: Double(samples.count) / Double(rate))
    }
}

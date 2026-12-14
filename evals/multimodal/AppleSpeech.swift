// Optional macOS 26 controls. Read 16 kHz, mono, signed little-endian PCM from stdin.
import AVFoundation
import Speech

func transcribe<M: SpeechModule>(_ module: M, text: @escaping @Sendable (M.Result) -> AttributedString) async throws {
    let analyzer = SpeechAnalyzer(modules: [module])
    guard let format = await module.availableCompatibleAudioFormats.first(where: {
        $0.sampleRate == 16000 && $0.channelCount == 1 && $0.commonFormat == .pcmFormatInt16
    }) else { throw ProbeError.unsupportedFormat }

    let (stream, sink) = AsyncStream<AnalyzerInput>.makeStream()
    let reader = Task {
        var final = "", shown = ""
        for try await result in module.results {
            let fragment = String(text(result).characters).trimmingCharacters(in: .whitespacesAndNewlines)
            let draft = [final, fragment].filter { !$0.isEmpty }.joined(separator: " ")
            if result.isFinal { final = draft }
            if draft != shown {
                FileHandle.standardError.write(Data("Draft  \(draft)\n".utf8))
                shown = draft
            }
        }
        return final
    }
    try await analyzer.start(inputSequence: stream)
    var pending = Data()
    while let data = try FileHandle.standardInput.read(upToCount: 640), !data.isEmpty {
        pending.append(data)
        let count = pending.count / 2
        if count == 0 { continue }
        guard let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)),
              let samples = pcm.int16ChannelData else { throw ProbeError.unsupportedFormat }
        pcm.frameLength = AVAudioFrameCount(count)
        pending.withUnsafeBytes { raw in
            _ = memcpy(samples[0], raw.baseAddress!, count * 2)
        }
        pending.removeFirst(count * 2)
        sink.yield(AnalyzerInput(buffer: pcm))
    }
    sink.finish()
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    let result = try await reader.value
    guard pending.isEmpty else { throw ProbeError.incompleteSample }
    print(result)
}

enum ProbeError: Error { case unsupportedFormat, incompleteSample }

@main struct AppleSpeech {
    static func main() async {
        do {
            switch CommandLine.arguments.dropFirst().first {
            case "speech":
                let locale = Locale(identifier: "en_IN")
                guard await SpeechTranscriber.installedLocales.contains(locale) else {
                    fail("Apple Speech en_IN is not installed.")
                }
                try await transcribe(SpeechTranscriber(locale: locale, preset: .progressiveTranscription)) { $0.text }
            case "dictation":
                let locale = Locale(identifier: "en_US")
                guard await DictationTranscriber.installedLocales.contains(locale) else {
                    fail("Apple Dictation en_US is not installed.")
                }
                try await transcribe(DictationTranscriber(locale: locale, preset: .progressiveShortDictation)) { $0.text }
            default: fail("Expected speech or dictation.")
            }
        } catch { fail(String(describing: error)) }
    }

    static func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data("\(message)\n".utf8))
        exit(2)
    }
}

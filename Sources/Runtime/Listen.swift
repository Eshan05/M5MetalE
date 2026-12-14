import AVFoundation
import Darwin
import Foundation
import MetalEngine
import os

private struct ListenError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

private func report(_ message: String) {
    FileHandle.standardError.write(Data(message.utf8))
}

private final class Utterance {
    let stream: LFM3TranscriptionStream
    private let terminal = isatty(STDERR_FILENO) != 0
    private var showingDraft = false
    private(set) var emitted = false

    init(rate: Int, drafts: Bool) throws {
        stream = try LFM3TranscriptionStream(store: OllamaModel(name: "lfm3-omni:latest"),
                                              sampleRate: rate, drafts: drafts)
    }

    func accept(_ samples: [Float], stopping: () -> Bool) throws {
        guard let draft = try stream.push(samples, stopping: stopping) else { return }
        emitted = true
        let line = draft.components(separatedBy: .controlCharacters).joined(separator: " ")
        if terminal {
            var size = winsize()
            let columns = ioctl(STDERR_FILENO, TIOCGWINSZ, &size) == 0 ? Int(size.ws_col) : 80
            report("\r\u{1b}[2KDraft  " + line.suffix(max(1, columns - 8)))
            showingDraft = true
        } else {
            report("Draft  \(line)\n")
        }
    }

    func clearDraft() {
        if showingDraft { report("\r\u{1b}[2K") }
    }
}

// Read available bytes immediately. Pipe boundaries need not be sample-aligned.
private func readPCM(_ utterance: Utterance) throws {
    var bytes = [UInt8](repeating: 0, count: 4096)
    var pending = 0
    var header = true
    while true {
        let n = bytes.withUnsafeMutableBytes {
            Darwin.read(STDIN_FILENO, $0.baseAddress! + pending, $0.count - pending)
        }
        if n < 0 && errno == EINTR { continue }
        guard n >= 0 else { throw ListenError("PCM input failed") }
        let count = pending + n
        if header && count < 12 && n > 0 { pending = count; continue }
        if header && count >= 12 && bytes.starts(with: "RIFF".utf8) && bytes[8..<12].elementsEqual("WAVE".utf8) {
            throw ListenError("WAV header detected. Pipe raw mono 16 kHz s16le samples.")
        }
        header = false
        if count >= 2 {
            let packet: [Float] = bytes.withUnsafeBytes { raw in
                stride(from: 0, to: count - 1, by: 2).map {
                    Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: $0, as: Int16.self))) / 32768
                }
            }
            try utterance.accept(packet) {
                guard utterance.emitted else { return false }
                var descriptor = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
                return poll(&descriptor, 1, 0) > 0 && descriptor.revents & Int16(POLLHUP) != 0
            }
        }
        pending = count % 2
        if pending == 1 { bytes[0] = bytes[count - 1] }
        if n == 0 {
            guard pending == 0 else { throw ListenError("Incomplete two-byte PCM sample") }
            return
        }
    }
}

private typealias Packets = AsyncThrowingStream<[Float], Error>

// Install outside the main actor. The tap only copies samples into a bounded
// channel. Model work must never run on the audio callback thread.
private func installCapture(_ input: AVAudioInputNode, format: AVAudioFormat,
                            sink: Packets.Continuation) {
    let rate = format.sampleRate
    input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
        guard let planes = buffer.floatChannelData, buffer.format.sampleRate == rate else {
            sink.finish(throwing: ListenError("Microphone format changed. Start a new recording."))
            return
        }
        let channels = Int(buffer.format.channelCount)
        var mono = [Float](repeating: 0, count: Int(buffer.frameLength))
        for ch in 0..<channels {
            for i in mono.indices { mono[i] += planes[ch][i * buffer.stride] / Float(channels) }
        }
        if case .dropped = sink.yield(mono) {
            sink.finish(throwing: ListenError("Microphone queue full. Retry with --final-only."))
        }
    }
}

@MainActor private func record(drafts: Bool) async throws -> Utterance {
    guard await AVCaptureDevice.requestAccess(for: .audio) else {
        throw ListenError("Microphone access denied. Check System Settings → Privacy & Security → Microphone.")
    }
    let engine = AVAudioEngine()
    let input = engine.inputNode
    let format = input.outputFormat(forBus: 0)
    guard format.channelCount > 0, format.commonFormat == .pcmFormatFloat32,
          (8000...192000).contains(format.sampleRate) else {
        throw ListenError("No compatible microphone input. Check System Settings → Sound → Input.")
    }
    let rate = Int(format.sampleRate)
    let utterance = try Utterance(rate: rate, drafts: drafts)
    let (packets, sink) = Packets.makeStream(bufferingPolicy: .bufferingOldest(96))
    installCapture(input, format: format, sink: sink)
    // Stop capture even if the decoder is still generating a draft. Return,
    // the timer and cleanup can race, so stop the engine exactly once.
    let active = OSAllocatedUnfairLock(uncheckedState: Optional(engine))
    @Sendable func stop() {
        sink.finish()
        active.withLockUnchecked { running in
            running?.stop()
            running = nil
        }
    }
    defer {
        stop()
        input.removeTap(onBus: 0)
        utterance.clearDraft()
    }
    try engine.start()
    report("Listening · Return to finish · Ctrl-C to cancel · 20 s maximum\n")
    DispatchQueue.global().async {
        _ = readLine()
        stop()
    }
    let seconds = LFM3TranscriptionStream.maximumSeconds
    DispatchQueue.global().asyncAfter(deadline: .now() + .seconds(seconds)) { stop() }
    var remaining = rate * seconds
    for try await packet in packets {
        let samples = Array(packet.prefix(remaining))
        try utterance.accept(samples) { active.withLockUnchecked { $0 == nil } }
        remaining -= samples.count
        if remaining == 0 { break }
    }
    return utterance
}

@MainActor func listen(_ args: [String]) async throws {
    let mic = args.contains("--mic")
    guard args.allSatisfy({ ["--mic", "--final-only"].contains($0) }),
          mic == (isatty(STDIN_FILENO) != 0) else {
        throw ListenError("Pipe raw mono 16 kHz s16le PCM or use --mic in a terminal.")
    }
    let drafts = !args.contains("--final-only")
    do {
        let utterance: Utterance
        if mic {
            utterance = try await record(drafts: drafts)
        } else {
            utterance = try Utterance(rate: 16000, drafts: drafts)
            defer { utterance.clearDraft() }
            try readPCM(utterance)
        }
        print(try utterance.stream.finish())
    } catch LFM3TranscriptionStream.Failure.tooLong {
        throw ListenError("Input exceeds 20 seconds. Split it into shorter utterances.")
    } catch LFM3TranscriptionStream.Failure.emptyInput {
        throw ListenError("No audio samples received.")
    }
}

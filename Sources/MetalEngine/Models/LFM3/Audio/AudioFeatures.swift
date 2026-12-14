import Foundation

/// Log-mel front-end for the LFM3 Omni audio encoder.
///
/// Port of Ollama's `mlxrunner/model/lfm3/lfm3audio/features.go`: Hann
/// windowed STFT (NFFT 400, hop 160), Slaney mel filters (128 bins, unit
/// area in Hz), log10 with a floor, then (v + 4) / 4 normalization.
/// Features are mel-major: `data[mel * frames + frame]`.
public struct LFM3AudioFeatures {
    public let data: [Float]
    public let frames: Int
    public let tokens: Int
}

public struct LFM3AudioFrontend {
    public static let sampleRate = 16000
    public static let melBins = 128
    public static let nfft = 400
    public static let hopLength = 160
    public static let winLength = 400
    public static let logFloor: Float = -12
    public static let normOffset: Float = 4
    public static let normDivisor: Float = 4
    public static let encoderStride = 8

    private let window: [Float]
    private let filters: [Double]   // [mel, bin]
    private let bins: Int
    private let fft: RadixFFT

    public init() {
        window = (0..<Self.winLength).map { i in
            Float(0.5 - 0.5 * cos(2 * Double.pi * Double(i) / Double(Self.winLength)))
        }
        filters = Self.slaneyMelFilters(bins: Self.nfft / 2 + 1, mels: Self.melBins,
                                        sampleRate: Double(Self.sampleRate))
        bins = Self.nfft / 2 + 1
        fft = RadixFFT(Self.nfft)
    }

    /// Spectrogram frame count for a clip of n samples (right-padded to a
    /// whole frame, so trailing samples are never dropped).
    public static func frames(samples n: Int) -> Int {
        if n < nfft { return 1 }
        return 1 + (n - nfft + hopLength - 1) / hopLength
    }

    /// Number of encoder outputs, and so of audio placeholder tokens.
    public static func tokenCount(samples n: Int) -> Int {
        (frames(samples: n) + encoderStride - 1) / encoderStride
    }

    public func extract(samples: [Float]) -> LFM3AudioFeatures {
        let frames = Self.frames(samples: samples.count)
        var padded = samples
        let need = (frames - 1) * Self.hopLength + Self.nfft
        if need > padded.count {
            padded += [Float](repeating: 0, count: need - padded.count)
        }
        let mels = Self.melBins
        var out = [Float](repeating: 0, count: mels * frames)
        var input = [ComplexNumber](repeating: .zero, count: Self.nfft)
        var spectrum = [ComplexNumber](repeating: .zero, count: Self.nfft)
        var scratch = [ComplexNumber](repeating: .zero, count: Self.nfft)
        var power = [Double](repeating: 0, count: bins)
        for f in 0..<frames {
            let base = f * Self.hopLength
            for i in 0..<Self.nfft {
                input[i] = ComplexNumber(re: Double(padded[base + i]) * Double(window[i]), im: 0)
            }
            fft.transform(out: &spectrum, outOffset: 0, n: Self.nfft, input: input,
                          inOffset: 0, stride: 1, factorIndex: 0, scratch: &scratch)
            for k in 0..<bins {
                power[k] = spectrum[k].re * spectrum[k].re + spectrum[k].im * spectrum[k].im
            }
            for m in 0..<mels {
                var mel = 0.0
                for k in 0..<bins {
                    mel += filters[m * bins + k] * power[k]
                }
                var v = Double(Self.logFloor)
                if mel > 0 { v = max(log10(mel), Double(Self.logFloor)) }
                out[m * frames + f] = Float((v + Double(Self.normOffset)) / Double(Self.normDivisor))
            }
        }
        return LFM3AudioFeatures(
            data: out, frames: frames,
            tokens: (frames + Self.encoderStride - 1) / Self.encoderStride
        )
    }

    /// Slaney mel triangular filters from 0 Hz to Nyquist, each normalized
    /// to unit area in Hz.
    static func slaneyMelFilters(bins: Int, mels: Int, sampleRate: Double) -> [Double] {
        let breakHz = 1000.0
        let breakMel = 15.0
        let logStep = log(6.4) / 27
        func hzToMel(_ hz: Double) -> Double {
            hz < breakHz ? 3 * hz / 200 : breakMel + log(hz / breakHz) / logStep
        }
        func melToHz(_ mel: Double) -> Double {
            mel < breakMel ? 200 * mel / 3 : breakHz * exp(logStep * (mel - breakMel))
        }
        let nyquist = sampleRate / 2
        let top = hzToMel(nyquist)
        let edges = (0..<(mels + 2)).map { melToHz(top * Double($0) / Double(mels + 1)) }
        var filters = [Double](repeating: 0, count: mels * bins)
        for m in 0..<mels {
            let left = edges[m], center = edges[m + 1], right = edges[m + 2]
            let area = 2 / (right - left)
            for k in 0..<bins {
                let hz = nyquist * Double(k) / Double(bins - 1)
                let rising = (hz - left) / (center - left)
                let falling = (right - hz) / (right - center)
                let v = min(rising, falling)
                if v > 0 { filters[m * bins + k] = v * area }
            }
        }
        return filters
    }

    // MARK: - WAV

    /// Decodes a RIFF/WAVE file (PCM 16/24/32-bit or IEEE float) to mono
    /// float samples at its native rate.
    public static func decodeWAV(_ data: Data) throws -> (samples: [Float], rate: Int) {
        let decoded = try decodeWAVWithSilence(data)
        return (decoded.samples, decoded.rate)
    }

    /// Detect exact silence across channels before downmix can cancel a signal.
    public static func decodeWAVWithSilence(_ data: Data) throws -> (
        samples: [Float], rate: Int, isSilent: Bool
    ) {
        func u32(_ offset: Int) -> UInt32 {
            data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: UInt32.self) }
        }
        func u16(_ offset: Int) -> UInt16 {
            data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: UInt16.self) }
        }
        guard data.count > 44, u32(0) == 0x4646_4952, u32(8) == 0x4556_4157 else {
            throw SafetensorsError.badHeader
        }
        var offset = 12
        var channels = 0, rate = 0, bits = 0, format = 0
        var payload: (start: Int, count: Int)?
        while offset + 8 <= data.count {
            let id = u32(offset)
            let size = Int(u32(offset + 4))
            let body = offset + 8
            if id == 0x2074_6d66 {   // "fmt "
                guard size >= 16, size <= data.count - body else { throw SafetensorsError.badHeader }
                format = Int(u16(body))
                channels = Int(u16(body + 2))
                rate = Int(u32(body + 4))
                bits = Int(u16(body + 14))
            } else if id == 0x6174_6164 {   // "data"
                payload = (body, min(size, data.count - body))
                break
            }
            offset = body + size + (size % 2)
        }
        guard let payload, channels > 0, rate > 0,
              (format == 1 && [16, 24, 32].contains(bits)) || (format == 3 && bits == 32)
        else { throw SafetensorsError.badHeader }
        let bytesPerSample = bits / 8
        let frames = payload.count / (bytesPerSample * channels)
        var samples = [Float](repeating: 0, count: frames)
        var isSilent = frames > 0 && ((format == 1 && [16, 24, 32].contains(bits))
                                     || (format == 3 && bits == 32))
        data.withUnsafeBytes { raw in
            for f in 0..<frames {
                var sum: Float = 0
                for ch in 0..<channels {
                    let o = payload.start + (f * channels + ch) * bytesPerSample
                    let v: Float
                    if format == 3 && bits == 32 {
                        v = raw.loadUnaligned(fromByteOffset: o, as: Float.self)
                    } else if bits == 16 {
                        v = Float(Int16(bitPattern: raw.loadUnaligned(fromByteOffset: o, as: UInt16.self))) / 32768
                    } else if bits == 24 {
                        let b0 = UInt32(raw[o]), b1 = UInt32(raw[o + 1]), b2 = UInt32(raw[o + 2])
                        var v24 = b0 | (b1 << 8) | (b2 << 16)
                        if v24 & 0x80_0000 != 0 { v24 |= 0xFF00_0000 }
                        v = Float(Int32(bitPattern: v24)) / 8388608
                    } else if bits == 32 {
                        v = Float(Int32(bitPattern: raw.loadUnaligned(fromByteOffset: o, as: UInt32.self))) / 2147483648
                    } else {
                        v = 0
                    }
                    isSilent = isSilent && v == 0
                    sum += v
                }
                samples[f] = sum / Float(channels)
            }
        }
        guard samples.allSatisfy(\.isFinite) else { throw SafetensorsError.badHeader }
        return (samples, rate, isSilent)
    }

    /// Linear resampler (only used when the clip is not already at 16 kHz).
    public static func resample(_ samples: [Float], from: Int, to: Int) -> [Float] {
        if from == to || samples.isEmpty { return samples }
        let count = Int(Double(samples.count) * Double(to) / Double(from))
        return (0..<count).map { i in
            let src = Double(i) * Double(from) / Double(to)
            let j = Int(src)
            let frac = Float(src - Double(j))
            let a = samples[min(j, samples.count - 1)]
            let b = samples[min(j + 1, samples.count - 1)]
            return a + (b - a) * frac
        }
    }
}

struct ComplexNumber {
    var re: Double
    var im: Double
    static let zero = ComplexNumber(re: 0, im: 0)
    static func + (a: Self, b: Self) -> Self { Self(re: a.re + b.re, im: a.im + b.im) }
    static func * (a: Self, b: Self) -> Self {
        Self(re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re)
    }
}

/// Recursive mixed-radix FFT (the STFT size 400 is not a power of two).
struct RadixFFT {
    let n: Int
    let factors: [Int]
    let twiddle: [ComplexNumber]

    init(_ n: Int) {
        self.n = n
        var tw = [ComplexNumber](repeating: .zero, count: n)
        for k in 0..<n {
            let angle = -2 * Double.pi * Double(k) / Double(n)
            tw[k] = ComplexNumber(re: cos(angle), im: sin(angle))
        }
        twiddle = tw
        var fs: [Int] = []
        var rest = n
        var factor = 2
        while rest > 1 {
            while rest % factor != 0 { factor += 1 }
            fs.append(factor)
            rest /= factor
        }
        factors = fs
    }

    func transform(
        out: inout [ComplexNumber], outOffset: Int, n: Int,
        input: [ComplexNumber], inOffset: Int, stride: Int,
        factorIndex: Int, scratch: inout [ComplexNumber]
    ) {
        if n == 1 {
            out[outOffset] = input[inOffset]
            return
        }
        let radix = factors[factorIndex]
        let m = n / radix
        for r in 0..<radix {
            transform(out: &out, outOffset: outOffset + r * m, n: m,
                     input: input, inOffset: inOffset + r * stride,
                     stride: stride * radix, factorIndex: factorIndex + 1,
                     scratch: &scratch)
        }
        let step = self.n / n
        for k in 0..<m {
            for r in 0..<radix {
                scratch[r] = out[outOffset + r * m + k]
            }
            for q in 0..<radix {
                let i = k + q * m
                var sum = ComplexNumber.zero
                for r in 0..<radix {
                    sum = sum + scratch[r] * twiddle[(r * i * step) % self.n]
                }
                out[outOffset + i] = sum
            }
        }
    }
}

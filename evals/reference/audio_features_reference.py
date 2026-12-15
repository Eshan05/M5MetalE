"""Audio front-end reference: direct numpy port of Ollama lfm3audio/features.go."""
import math
import sys
import wave

import numpy as np


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0, rate


def slaney_filters(bins, mels, sample_rate):
    break_hz, break_mel = 1000.0, 15.0
    log_step = math.log(6.4) / 27
    def hz_to_mel(hz):
        return 3 * hz / 200 if hz < break_hz else break_mel + math.log(hz / break_hz) / log_step
    def mel_to_hz(mel):
        return 200 * mel / 3 if mel < break_mel else break_hz * math.exp(log_step * (mel - break_mel))
    nyquist = sample_rate / 2
    top = hz_to_mel(nyquist)
    edges = [mel_to_hz(top * i / (mels + 1)) for i in range(mels + 2)]
    filters = np.zeros((mels, bins))
    for m in range(mels):
        left, center, right = edges[m], edges[m + 1], edges[m + 2]
        area = 2 / (right - left)
        for k in range(bins):
            hz = nyquist * k / (bins - 1)
            rising = (hz - left) / (center - left)
            falling = (right - hz) / (right - center)
            v = min(rising, falling)
            if v > 0:
                filters[m, k] = v * area
    return filters


def extract(samples, nfft=400, hop=160, mels=128, rate=16000):
    n = len(samples)
    frames = 1 if n < nfft else 1 + (n - nfft + hop - 1) // hop
    need = (frames - 1) * hop + nfft
    padded = np.zeros(need, dtype=np.float32)
    padded[:n] = samples
    window = np.array([0.5 - 0.5 * math.cos(2 * math.pi * i / nfft) for i in range(nfft)], dtype=np.float64)
    filters = slaney_filters(nfft // 2 + 1, mels, rate)
    out = np.zeros((mels, frames), dtype=np.float32)
    for f in range(frames):
        frame = padded[f * hop: f * hop + nfft].astype(np.float64) * window
        spectrum = np.fft.fft(frame)
        power = (spectrum.real ** 2 + spectrum.imag ** 2)[: nfft // 2 + 1]
        mel = filters @ power
        v = np.where(mel > 0, np.maximum(np.log10(np.maximum(mel, 1e-30)), -12.0), -12.0)
        out[:, f] = ((v + 4) / 4).astype(np.float32)
    return out, frames


if __name__ == "__main__":
    samples, rate = read_wav(sys.argv[1] if len(sys.argv) > 1 else "evals/reference/speech.wav")
    feats, frames = extract(samples, rate=rate)
    np.savetxt("evals/reference/audio_features_py.txt", feats.reshape(-1), fmt="%.9g")
    print("frames", frames, "tokens", (frames + 7) // 8, "mels", feats.shape[0])

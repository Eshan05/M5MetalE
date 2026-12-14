"""Exercise the release CLI with stored PCM. Never request the microphone."""
import json
from pathlib import Path
import select
import signal
import subprocess
import time
import wave

ROOT = Path(__file__).resolve().parents[2]
WAV = ROOT / "evals/m5-air/repro/fixtures"
LISTEN = [ROOT / "metal", "listen"]
PROMPT = "Transcribe the audio. Output only the transcript."


def pcm(path):
    with wave.open(str(path)) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (16000, 1, 2)
        return clip.readframes(clip.getnframes())


def listen(data, *args, error=None):
    trial = subprocess.run([*LISTEN, *args], input=data, capture_output=True, timeout=30)
    if error:
        assert trial.returncode > 0 and error in trial.stderr and not trial.stdout, trial
        return
    assert trial.returncode == 0, trial.stderr
    lines = trial.stderr.decode().splitlines()
    assert all(line.startswith("Draft  ") for line in lines), lines
    if args:
        assert not lines, lines
    return trial.stdout.decode().strip(), len(lines)


def fixtures():
    with subprocess.Popen([ROOT / ".build/release/lfm3-check", "--media-batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as worker:
        try:
            clips = sorted(WAV.glob("*.wav"))
            assert len(clips) == 12
            for path in clips:
                samples = pcm(path)
                if any(samples):
                    print(json.dumps([dict(wave=str(path), prompt=PROMPT, limit=128)]),
                          file=worker.stdin, flush=True)
                    assert select.select([worker.stdout], [], [], 30)[0]
                    expected = json.loads(worker.stdout.readline())["text"][0].strip()
                else:
                    expected = "NO SPEECH"
                final, count = listen(samples)
                single, _ = listen(samples, "--final-only")
                assert final == single == expected, (path, final, single, expected)
                if path.stem == "silence":
                    assert count == 0
                if path.stem == "fox396":
                    assert final == "The quick brown fox jumps over the lazy dog." and count > 0
                print(path.stem, "matched, drafts", count, flush=True)
        finally:
            worker.stdin.close()
            worker.wait(timeout=10)
        assert worker.returncode == 0


def packet_boundaries():
    data = pcm(WAV / "fox396.wav")
    with subprocess.Popen(LISTEN, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0) as child:
        try:
            # A draft must arrive with stdin still open. Split across sample boundaries.
            for start, stop in [(0, 1), (1, 11), (11, 257), (257, 48001)]:
                child.stdin.write(data[start:stop])
                time.sleep(.025)
            assert select.select([child.stderr], [], [], 15)[0], "draft stalled until EOF"
            assert child.stderr.readline().startswith(b"Draft  ")
            assert not select.select([child.stdout], [], [], 0)[0], "premature final"
            out, err = child.communicate(data[48001:], timeout=15)
            assert child.returncode == 0 and out == b"The quick brown fox jumps over the lazy dog.\n", err
        finally:
            if child.poll() is None:
                child.kill()
    listen(b"", error=b"No audio")
    listen(b"\x01", error=b"Incomplete")
    listen((WAV / "fox396.wav").read_bytes(), error=b"WAV header")
    assert listen(bytes(640000)) == ("NO SPEECH", 0)
    listen(bytes(640002), error=b"exceeds 20")
    print("Live draft, split samples, clean stdout, invalid inputs and 20 s boundary passed")


def paced_audio():
    data = pcm(WAV / "fox396.wav")
    for cancel in (False, True):
        start = time.monotonic()
        with subprocess.Popen(LISTEN, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, bufsize=0) as child:
            try:
                first = None
                for i in range(0, len(data), 640):
                    time.sleep(max(0, start + (i + 640) / 32000 - time.monotonic()))
                    child.stdin.write(data[i:i + 640])
                    if first is None and select.select([child.stderr], [], [], 0)[0]:
                        assert child.stderr.readline().startswith(b"Draft  ")
                        first = time.monotonic() - start
                        if cancel:
                            child.send_signal(signal.SIGINT)
                            break
                assert first is not None, "missing draft during real-time delivery"
                if cancel:
                    assert child.wait(timeout=5) in (-signal.SIGINT, 130)
                    assert not child.stdout.read()
                    print("Cancelled after draft without a final transcript")
                else:
                    out, _ = child.communicate(timeout=15)
                    assert child.returncode == 0
                    assert out == b"The quick brown fox jumps over the lazy dog.\n"
                    print(f"20 ms packets, first draft observed at {first:.2f} s, correct final")
            finally:
                if child.poll() is None:
                    child.kill()


if __name__ == "__main__":
    fixtures()
    packet_boundaries()
    paced_audio()

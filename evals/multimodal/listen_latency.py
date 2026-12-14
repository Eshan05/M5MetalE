"""Replay annotated single utterances at speaking speed. Print one JSON record per trial."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import threading
import time
import wave
from difflib import SequenceMatcher

# Approximate word ends in ms from SpeechTranscriber, trimmed at trailing silence.
ENDS = {
    "fox396": [840, 1080, 1380, 1680, 2160, 2280, 2460, 2880, 3180],
    "negation": [300, 480, 780, 960, 1080, 1600, 2040, 2340, 2460, 2820, 3060, 3720],
    "quiet": [240, 420, 540, 720, 900, 1140, 1320, 1560, 1800, 2280, 2400, 2840],
    "gapped": [300, 420, 660, 900, 1080, 1260, 1500, 1680, 2100, 2700, 5040, 5160, 5580, 6060, 6180, 6360, 6900, 7080, 7320, 7560, 8260],
}


def words(text):
    return re.findall("[a-z0-9]+", text.lower())


def matches(reference, hypothesis):
    align = SequenceMatcher(None, reference, hypothesis, autojunk=False)
    return {i + k for i, _, n in align.get_matching_blocks() for k in range(n)}


def replay(command, path):
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        data = wav.readframes(wav.getnframes())
    events = []
    lag = 0
    start = time.monotonic()

    def elapsed():
        return (time.monotonic() - start) * 1000

    def collect(stream, kind):
        for line in stream:
            events.append((elapsed(), kind, line.decode().rstrip()))

    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0) as child:
        readers = [threading.Thread(target=collect, args=pair) for pair in
                   [(child.stderr, "draft"), (child.stdout, "final")]]
        for reader in readers:
            reader.start()
        try:
            for i in range(0, len(data), 640):
                packet = data[i:i + 640]
                target = (i + len(packet)) / 32
                time.sleep(max(0, (target - elapsed()) / 1000))
                if child.stdin.write(packet) != len(packet):
                    raise RuntimeError("short write")
                lag = max(lag, elapsed() - target)
            end = elapsed()
            child.stdin.close()
            status = child.wait(timeout=20)
        finally:
            if child.poll() is None:
                child.kill()
            for reader in readers:
                reader.join()
    if status or any(k == "draft" and not s.startswith("Draft  ") for _, k, s in events):
        raise RuntimeError(events)
    (final,) = [(t, s) for t, k, s in events if k == "final"]
    drafts = [(round(t, 1), s[7:]) for t, k, s in sorted(events) if k == "draft"]
    return dict(drafts=drafts, final=final[1], final_ms=round(final[0], 1),
                finish_ms=round(final[0] - end, 1), sender_lag_ms=round(lag, 1))


def score(row, reference, ends):
    ref = words(reference)
    assert len(ref) == len(ends)
    final = words(row["final"])
    # A transient word earns no credit if a subsequent revision removes it.
    # Expose missing words separately. Never count an early guess as negative delay.
    stable = {i:row["final_ms"] for i in matches(ref, final)}
    active = set(stable)
    for t, draft in reversed(row["drafts"]):
        visible = matches(ref, words(draft))
        active.intersection_update(visible)
        for i in active:
            stable[i] = max(t, ends[i])
    row["delays_ms"] = [round(stable[i] - ms, 1) if i in stable else None for i, ms in enumerate(ends)]
    row["correct"] = final == ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path, nargs="+", help="release lfm3-check binaries, in initial order")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--apple", type=Path, help="also run the compiled AppleSpeech probe")
    args = parser.parse_args()
    if args.rounds < 1 or len({b.name for b in args.binaries}) != len(args.binaries):
        parser.error("Use positive rounds and distinct binary names.")
    base = Path(__file__).resolve().parents[1] / "m5-air" / "repro"
    refs = {c["wave"][:-4]: c["expect"] for c in json.loads((base / "cases/quality.json").read_text())
            if c.get("score") == "wer"}
    refs["fox396"] = "The quick brown fox jumps over the lazy dog."
    commands = {b.name: [str(b.resolve()), "--listen"] for b in args.binaries}
    required = set(commands)
    if args.apple:
        for mode in ("speech", "dictation"):
            if mode in commands:
                parser.error(f"Reserved control name: {mode}")
            commands[mode] = [str(args.apple.resolve()), mode]
    failed = False
    for i in range(args.rounds):
        for index, (name, ends) in enumerate(ENDS.items()):
            for engine in (commands if (index + i) % 2 == 0 else reversed(commands)):
                path = base / "fixtures" / (name+".wav")
                row = replay(commands[engine], path)
                score(row, refs[name], ends)
                print(json.dumps(dict(binary=engine, trial=i + 1, clip=name, **row)), flush=True)
                failed |= engine in required and not row["correct"]
    if failed:
        raise SystemExit("Final text differed from the annotated reference. See the saved trials.")

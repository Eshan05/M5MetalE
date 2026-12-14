"""Check token parity, then pool timings within each case and policy."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys

AIR = Path(__file__).resolve().parents[1]
EXPECTED = {r["name"]: r["digest"] for r in map(json.loads, (AIR / "decode.jsonl").read_text().splitlines())}
SHORT = json.loads((AIR / "attention/ids.json").read_text())
SUITES = {
    "long": (3, 4, ["serial", "adaptive", "suffix", "jacobi"]),
    "short": (3, 4, ["serial", "adaptive"]),
    "fresh": (5, 4, ["serial", "adaptive"]),
    "boundary": (4, 1, ["serial", "jacobi"]),
    "memory-serial": (1, 2, ["serial"]),
    "memory-adaptive": (1, 2, ["adaptive"]),
    "soak": (3, 12, ["serial", "adaptive"]),
}


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def check(path):
    if path.suffix == ".gz":
        raw = gzip.decompress(path.read_bytes()).decode()
        path = path.with_suffix("")
    else:
        raw = path.read_text()
    count, rounds, modes = SUITES[path.stem]
    data = defaultdict(dict)
    for r in map(json.loads, raw.splitlines()):
        key = (r["name"], r["length"])
        sample = (r["mode"], r["round"])
        times = r["ms"]
        if sample in data[key] or len(times) != len(r["ids"]) or not times or times != sorted(times):
            raise ValueError(f"Invalid trial {key}, {sample}")
        if r["accepted"] + r["trials"] + r["serial"] != len(times) or r["elapsed"]*1000 < times[-1]:
            raise ValueError(f"Invalid accounting {key}, {sample}")
        data[key][sample] = r
    if len(data) != count:
        raise ValueError(f"{path}: expected {count} cases")
    for (name, length), samples in data.items():
        if set(samples) != {(m, i) for m in modes for i in range(-1, rounds)}:
            raise ValueError(f"Incomplete trials for {name}")
        ids = samples[modes[0], -1]["ids"]
        if any(s["ids"] != ids for s in samples.values()):
            raise ValueError(f"Greedy mismatch for {name}")
        if path.stem in ("long", "soak", "memory-serial", "memory-adaptive") and (length != 32640 or digest(ids) != EXPECTED[name]):
            raise ValueError(f"32K archive mismatch for {name}")
        if path.stem == "short" and (length != 4096 or ids != SHORT[f"4096/{name}"]):
            raise ValueError(f"4K archive mismatch for {name}")
        for mode in modes:
            rows = [samples[mode, i] for i in range(rounds)]
            gaps = sorted(b-a for r in rows for a, b in zip(r["ms"], r["ms"][1:]))
            n = len(ids) * rounds
            sec = sum(r["elapsed"] for r in rows)
            wins = ""
            if mode != "serial" and "serial" in modes:
                wins = sum(r["elapsed"] < samples["serial", r["round"]]["elapsed"] for r in rows)
            yield dict(suite=path.stem, name=name, length=length, mode=mode, rounds=rounds,
                       faster_pairs=wins, tokens=n, seconds=round(sec, 5), tok_s=round(n/sec, 2),
                       p95_gap_ms=round(gaps[ceil(.95*len(gaps))-1], 2) if gaps else "",
                       gpu_mJ_token=round(sum(r["mJ"] for r in rows)/n, 2),
                       peak_MB=round(max(r["peak"] for r in rows), 1),
                       verify_calls=sum(r["trials"] for r in rows),
                       draft_tokens=sum(r["proposals"] for r in rows),
                       accepted=sum(r["accepted"] for r in rows), sha256=digest(ids))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Pass one or more benchmark .jsonl or .jsonl.gz files")
    rows = [row for arg in sys.argv[1:] for row in check(Path(arg))]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

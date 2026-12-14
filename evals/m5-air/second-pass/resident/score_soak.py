"""Validate a 15-minute interleaved run before reporting paired timing and energy."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import struct
import sys

here = Path(__file__).resolve().parent
path = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "soak.csv.gz"
fixture = here.parents[2] / "long-context/results/q8.jsonl"
expected = {hashlib.sha256(struct.pack("<128I", *r["generated"])).hexdigest()
            for r in map(json.loads, fixture.read_text().splitlines()) if r["name"] == "incident-handoff"}
if len(expected) != 1:
    raise ValueError("Missing or ambiguous incident baseline")
with gzip.open(path, "rt") as f:
    rows = list(csv.DictReader(f))

def p95(values):
    return sorted(values)[ceil(.95*len(values))-1]

if len(rows) < 6 or len(rows) % 2:
    raise ValueError("Incomplete pairs")
for i, row in enumerate(rows):
    pair = i//2 - 1
    arm = 2*((i+pair) % 2)
    if (int(row["pair"]), int(row["arm"])) != (pair, arm) or row["ids"] not in expected:
        raise ValueError(f"Changed order or generated IDs at row {i}")
    for k in ("wall", "start", "meter", "mb", "peak", "gpu", "ecpu", "pcpu", "dram"):
        row[k] = float(row[k])
        if not isfinite(row[k]) or row[k] < 0:
            raise ValueError(f"Invalid {k} at row {i}")
    row["gaps"] = list(map(int, row["gaps"].split()))
    if (len(row["gaps"]) != 127 or min(row["gaps"]) <= 0 or row["wall"] < sum(row["gaps"])/1e6
            or row["meter"] < row["wall"] or row["mb"] <= 0 or row["peak"] < row["mb"]
            or min(row["gpu"], row["dram"]) <= 0 or row["thermal"] not in ("0", "1", "2", "3")):
        raise ValueError(f"Invalid measurements at row {i}")
    if i > 2 and row["start"] < rows[i-1]["start"] + rows[i-1]["meter"]:
        raise ValueError(f"Overlapping intervals at row {i}")
    row["components"] = sum(row[k] for k in ("gpu", "dram", "ecpu", "pcpu"))
rows = rows[2:]
duration = rows[-1]["start"] + rows[-1]["meter"]
if duration < 900 or rows[-2]["start"] >= 901 or sum(r["wall"] for r in rows) < .95*duration:
    raise ValueError("Incomplete or interrupted endurance run")

def rate(data):
    return len(data)*128 / sum(r["wall"] for r in data)

base, queued = ([r for r in rows if r["arm"] == a] for a in ("0", "2"))
print("Pairs", len(base), "elapsed seconds", round(duration, 2))
for arm, data in enumerate((base, queued)):
    print("Arm", 2*arm, "thermal", Counter(r["thermal"] for r in data))
    for t in (0, 300, 600, None):
        block = [r for r in data if t is None or t <= r["start"] < (t+300 if t < 600 else duration)]
        tokens = 128*len(block)
        energy = [round(sum(r[k] for r in block)/tokens, 3) for k in ("gpu","dram","components")]
        print(t, "tok/s", round(rate(block), 3),
              "p95 gap ms", p95([g for r in block for g in r["gaps"]])/1000,
              "GPU, DRAM, component mJ/token", energy,
              "p95 MB", round(p95([r["mb"] for r in block]), 2))
print("Joint process peak MB", max(r["peak"] for r in rows))
for k in ("wall", "gpu", "dram", "components"):
    changes = [100*(b[k]/a[k]-1) for a,b in zip(base,queued)]
    print(k, "paired median %", round(median(changes), 3), "lower in", sum(d<0 for d in changes))

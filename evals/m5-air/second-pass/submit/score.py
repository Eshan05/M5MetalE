"""Check complete fixed-length comparisons before reporting paired queue timings."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("submit.csv")
with path.open() as stream:
    rows = list(csv.DictReader(stream))
fixtures = ("code-review", "fiction-analysis")
lengths = (4096, 32640)
arms = ("0", "1", "2")
metrics = ("encode_us", "submit_us", "gpu_us", "gap_us", "wall_us", "p95_ms")
trials = {(r["fixture"], int(r["tokens"]), int(r["round"]), r["arm"]): r for r in rows}
expected = set(product(fixtures, lengths, range(-1, 6), arms))
if len(rows) != len(expected) or set(trials) != expected:
    raise ValueError("Missing, duplicate or unexpected trials")

for key, row in trials.items():
    reference = trials[key[:2] + (-1, "0")]
    for field in ("ids", "resume"):
        if len(bytes.fromhex(row[field])) != 32 or row[field] != reference[field]:
            raise ValueError(f"{field} differs at {key}")
    for field in metrics:
        v = float(row[field])
        if not isfinite(v) or v < 0 or (field != "gap_us" and not v):
            raise ValueError(f"Invalid {field} at {key}")
    # GPU span must fit within measured decode. Allow timestamp rounding.
    if float(row["gpu_us"]) + float(row["gap_us"]) * 63/64 > float(row["wall_us"]) + 1:
        raise ValueError(f"GPU timings exceed wall clock at {key}")

print("IDs and resume logits matched. Thermal states:", sorted({r["thermal"] for r in rows}))
for length in lengths:
    print(length, "median per reply: production, Metal 4, callback control")
    samples = list(product(fixtures, [length], range(6)))
    for metric in metrics:
        values = [[float(trials[s + (arm,)][metric]) for s in samples] for arm in arms]
        print(metric, *[round(median(v), 3) for v in values])
        if metric in ("wall_us", "p95_ms"):
            for arm in (0, 2):
                changes = [100*(b/a - 1) for a, b in zip(values[arm], values[1])]
                print(f"  Metal 4 vs {arm}: {median(changes):+.3f}% paired, lower in {sum(c<0 for c in changes)}/12")
    for arm in arms:
        wall = [float(trials[s + (arm,)]["wall_us"]) for s in samples]
        print(f"arm {arm} pooled {len(wall)*1e6/sum(wall):.2f} tok/s")

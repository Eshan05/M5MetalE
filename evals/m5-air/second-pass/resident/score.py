"""Check complete fixed-length comparisons before reporting paired queue timings."""
from collections import Counter
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("resident.csv")
with path.open() as stream:
    rows = list(csv.DictReader(stream))
fixtures = ("code-review", "fiction-analysis")
lengths = (4096, 32640)
arms = ("0", "1", "2", "3")
metrics = ("encode_us", "submit_us", "gpu_us", "gap_us", "wall_us", "p95_ms")
trials = {(r["fixture"], int(r["tokens"]), int(r["round"]), r["arm"]): r for r in rows}
expected = set(product(fixtures, lengths, range(-1, 8), arms))
if len(rows) != len(expected) or set(trials) != expected:
    raise ValueError("Missing, duplicate or unexpected trials")

with Path(__file__).resolve().parent.joinpath("../submit/submit.csv").open() as stream:
    controls = {(r["fixture"], int(r["tokens"])): r for r in csv.DictReader(stream)
                if r["arm"] == "0" and r["round"] == "0"}
for key, row in trials.items():
    reference = controls[key[:2]]
    for field in ("ids", "resume"):
        if len(bytes.fromhex(row[field])) != 32 or row[field] != reference[field]:
            raise ValueError(f"{field} differs at {key}")
    for field in metrics:
        v = float(row[field])
        if not isfinite(v) or (field != "gap_us" and v <= 0):
            raise ValueError(f"Invalid {field} at {key}")
    # GPU span must fit within measured decode. Allow timestamp rounding.
    if float(row["gpu_us"]) + float(row["gap_us"]) * 63/64 > float(row["wall_us"]) + 1:
        raise ValueError(f"GPU timings exceed wall clock at {key}")

print("IDs and resume logits matched. Thermal states:", sorted({r["thermal"] for r in rows}))
for length in lengths:
    print(length, "median per reply: stock CPU, Metal 4 CPU, stock GPU, Metal 4 GPU")
    samples = list(product(fixtures, [length], range(8)))
    for metric in metrics:
        values = [[float(trials[s + (arm,)][metric]) for s in samples] for arm in arms]
        print(metric, *[round(median(v), 3) for v in values])
        if metric in ("wall_us", "p95_ms"):
            for arm, other in ((0,1), (0,2), (1,3), (0,3), (2,3)):
                changes = [100*(b/a - 1) for a, b in zip(values[arm], values[other])]
                print(f"  {other} vs {arm}: {median(changes):+.3f}% paired, lower in {sum(c<0 for c in changes)}/{len(changes)}")
    for arm in arms:
        wall = [float(trials[s + (arm,)]["wall_us"]) for s in samples]
        print(f"arm {arm} pooled {len(wall)*1e6/sum(wall):.2f} tok/s")

with path.with_name("boundaries.csv").open() as stream:
    checks = list(csv.DictReader(stream))
expected_tests = {("empty",1), ("one",1), ("stop",2), ("cancel",4), ("limit",1)}
for length in (255, 2048, 32640):
    groups = {}
    for r in checks:
        if int(r["tokens"]) != length:
            continue
        key = (r["test"], int(r["accepted"]))
        group = groups.setdefault(key, {})
        lag = float(r["return_ms"])
        if r["arm"] in group or not isfinite(lag) or lag < 0:
            raise ValueError(f"Invalid boundary timing or duplicate {key}")
        group[r["arm"]] = r
    if set(Counter(name for name, _ in groups).items()) != expected_tests:
        raise ValueError(f"Missing boundary groups at {length}")
    required = {("empty", 0), ("one", 1), ("limit", 9), ("stop", 1)}
    required.update(("cancel", n) for n in (1, 2, 5, 9))
    if not required <= groups.keys() or not any(t == "stop" and 1 < n < 9 for t,n in groups):
        raise ValueError(f"Incorrect boundary lengths at {length}")
    states = {}
    for key, group in groups.items():
        digests = {bytes.fromhex(r["state"]) for r in group.values()}
        if set(group) != set(arms) or len(digests) != 1 or len(next(iter(digests))) != 32:
            raise ValueError(f"State mismatch at {length} {key}")
        if states.setdefault(key[1], digests) != digests:
            raise ValueError(f"Different state for the same accepted length at {length} {key}")
    lags = [[float(g[a]["return_ms"]) for (t, n), g in groups.items()
             if t in ("cancel", "stop") and n < 9] for a in arms]
    print(length, "median early return ms", *[round(median(x), 4) for x in lags])
if len(checks) != 108:
    raise ValueError("Unexpected boundary rows")

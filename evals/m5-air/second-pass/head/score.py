"""Reconcile the isolated vocabulary projection and top-1 experiments."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("head.csv")
with path.open() as f:
    rows = list(csv.DictReader(f))
samples = list(product(range(28), (1, 2)))
arms = (1, -1, 2, -2, 4, -4)
runs = {(int(r["sample"]), int(r["round"]), int(r["arm"])): r for r in rows}
assert len(rows) == len(runs) and set(runs) == {(*s, a) for s in samples for a in arms}
for s in samples:
    values = [runs[s + (a,)] for a in arms]
    assert len({(r["score_bits"], r["id"]) for r in values}) == 1
    assert all(isfinite(float(r["gpu_us"])) and float(r["gpu_us"]) > 0 for r in values)
print("Thermal states", sorted({r["thermal"] for r in rows}))
for a in arms:
    t = [float(runs[s + (a,)]["gpu_us"]) for s in samples]
    print(f"arm {a:2} median {median(t):.2f} us")
    for b in ([1, -a] if a < -1 else [1] if a != 1 else []):
        ratios = [v / float(runs[s + (b,)]["gpu_us"]) for s, v in zip(samples, t)]
        print(f"  vs {b} paired time {100*(median(ratios)-1):+.2f}%  faster {sum(r<1 for r in ratios)}/{len(t)}")

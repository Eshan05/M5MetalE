"""Check coverage and complete score-vector parity before reporting wall time."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("tail.csv")
with path.open() as f:
    rows = list(csv.DictReader(f))
runs = {(r["fixture"], int(r["tokens"]), int(r["round"]), int(r["arm"])): r for r in rows}
tests = [("incident-handoff", 1024, -1)]
tests.extend(("superseded-decision", n, -2) for n in (31, 32, 33, 96, 97, 511, 512, 513, 543, 544, 545, 1001))
for n in (4096, 32640):
    cases = ["cross-document-join", "missing-evidence"]
    if n == 4096:
        cases.extend(["superseded-decision", "mid-window-format"])
    tests.extend(product(cases, [n], range(2)))
assert len(rows) == len(runs) and set(runs) == {(*s, a) for s in tests for a in (0, 1)}
for s in tests:
    a, b = (runs[s + (k,)] for k in (0, 1))
    for field in ("last", "step", "follow"):
        assert len(bytes.fromhex(a[field])) == 32 and a[field] == b[field], (s, field)
    for r in (a, b):
        for field in ("wall_ms", "gpu_ms"):
            assert isfinite(float(r[field])) and float(r[field]) > 0
print("Thermal states", sorted({r["thermal"] for r in rows}))
for n in (4096, 32640):
    pairs = [[float(runs[s + (k,)]["wall_ms"]) for k in (0, 1)] for s in tests if s[1] == n]
    changes = [100 * (b/a - 1) for a, b in pairs]
    print(n, "control/candidate median ms", *map(median, zip(*pairs)))
    print(f"paired change {median(changes):+.2f}%, faster {sum(c < 0 for c in changes)}/{len(changes)}")
    print([round(c, 2) for c in changes])

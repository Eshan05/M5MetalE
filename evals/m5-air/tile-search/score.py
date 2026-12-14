"""Recheck the archived sweeps and score the full-model pairs with Python 3."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
distinct = set()
count = 0
for name in ("initial", "extended", "tails"):
    by_case = defaultdict(lambda: defaultdict(dict))
    with (root / (name + ".csv")).open() as f:
        for row in csv.DictReader(f):
            key = (row["projection"], int(row["tokens"]))
            phase, tile, r = row["phase"], row["tile"], int(row["round"])
            times = by_case[key][phase, tile]
            ms = float(row["gpu_ms"])
            if row["match"] != "1" or not 0 < ms < math.inf or r in times:
                raise ValueError(row)
            times[r] = ms
            count += 1
            distinct.add((*key, tile))
    print(name)
    if len(by_case) != (20 if name == "tails" else 6):
        raise ValueError("Missing projection or size")
    for (role, n), records in by_case.items():
        confirm = {}
        for (phase, tile), times in records.items():
            if set(times) != set(range(1, 5 if phase == "screen" else 19)):
                raise ValueError(f"Incomplete {phase}: {role} {n} {tile}")
            if phase == "confirm":
                confirm[tile] = times
        # Control is always first in round 1.
        base = next(iter(confirm))
        assert base.endswith("b0")
        ratios = {t: median(a[r]/confirm[base][r] for r in a) for t, a in confirm.items()}
        best = min(ratios, key=ratios.get)
        print(f"{role:4} {n:3}  {base} -> {best}  {100*(ratios[best]-1):+.2f}%")
print(len(distinct), "unique shape/configuration pairs,", count, "GPU measurements")


def report(label, rows):
    def ratios(metric):
        return [float(x["after_"+metric])/float(x["ref_"+metric]) for x in rows]
    wall, gpu = ratios("ms"), ratios("gpu_ms")
    print(f"{label:10} {len(rows):3} pairs, {sum(v < 1 for v in wall):3} wins, "
          f"wall {100*(median(wall)-1):+.2f}%, GPU {100*(median(gpu)-1):+.2f}%")


digests = {}
for name, expected in (("paired", 192), ("select", 306), ("final", 450)):
    with (root / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    seen = set()
    groups = defaultdict(list)
    for x in rows:
        n = int(x["tokens"])
        key = (n, x["case"], x["round"])
        if key in seen or len(bytes.fromhex(x["logits_sha256"])) != 32:
            raise ValueError(x)
        if digests.setdefault(key[:2], x["logits_sha256"]) != x["logits_sha256"]:
            raise ValueError(f"Logits changed across trials for {key[:2]}")
        for field in ("ref_ms", "ref_gpu_ms", "after_ms", "after_gpu_ms"):
            if not 0 < float(x[field]) < math.inf:
                raise ValueError(x)
        seen.add(key)
        groups[(n+31)//32*32].append(x)
    if len(rows) != expected:
        raise ValueError(f"Incomplete {name}")
    for values in groups.values():
        if sum(x["first"] == "ref" for x in values) * 2 != len(values):
            raise ValueError("Unbalanced trial order")
    print(name, "by padded size")
    for size, values in sorted(groups.items()):
        report(str(size), values)
    active = {256} if name == "paired" else {256, 288, 320, 352, 416, 448, 480}
    if name == "final":
        active.remove(288)
    for flag in (True, False):
        report("tuned" if flag else "control", [x for n in groups if (n in active) == flag for x in groups[n]])

with (root / "boundaries.csv").open() as f:
    sessions = defaultdict(list)
    for row in csv.DictReader(f):
        pos = int(row["end"])
        history = sessions[row["name"]]
        if (history and pos <= history[-1]) or len(bytes.fromhex(row["logits_sha256"])) != 32:
            raise ValueError(row)
        history.append(pos)
if len(sessions) != 3 or any(len(h) != 40 or h[-1] != 9357 for h in sessions.values()):
    raise ValueError("Incomplete session checks")
print("120 consecutive append checks recorded")

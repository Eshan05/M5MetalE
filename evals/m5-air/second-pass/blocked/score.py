"""Check coverage and pair each timing by seed, position count and round."""
import csv
import math
from statistics import median
import sys

variants = ['base', 'branch', 'block2', 'block4', 'block8', 'block16']
lengths = [4096, 8192, 16384, 32643, 32768]
for path in sys.argv[1:]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    trials = {(int(r['positions']), r['variant'], int(r['round'])): r for r in rows}
    assert len(trials) == len(rows) == 24 * len(lengths) * len(variants)
    print(path, 'thermal', sorted({r['thermal'] for r in rows}))
    for n in lengths:
        for name in variants:
            samples = [trials[n, name, i] for i in range(24)]
            times = [float(r['us']) for r in samples]
            assert all(math.isfinite(t) and t > 0 for t in times)
            if name == 'base':
                baseline = times
            changes = [x/y - 1 for x, y in zip(times, baseline)]
            print(n, name, round(median(times), 2), round(100 * median(changes), 2),
                  sum(c < 0 for c in changes), max(float(r['maxAbs']) for r in samples),
                  max(int(r['neq']) for r in samples))

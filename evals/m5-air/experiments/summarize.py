"""Verify generated tokens and retain trial-level speculative timings without prompt text."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
archive = {r["name"]: r["digest"] for r in map(json.loads, (Path(__file__).resolve().parents[1] /
           "decode.jsonl").read_text().splitlines())}
modes = set(r['mode'] for r in rows)
names = set(r['name'] for r in rows)
if 'chain' in modes:
    expected = {'adaptive', 'chain'}
    cases = {'incident-handoff', 'fiction-analysis', 'code-review', 'extract'}
    rounds = 4
else:
    expected = {'serial', 'compact', 'adaptive'}
    cases = {'incident-handoff', 'fiction-analysis', 'code-review', 'extract', 'transform',
             'explain', 'implement', 'early-stop'}
    rounds = 6
keys = {(r['name'], r['mode'], r['round']) for r in rows}
if len(keys) != len(rows) or keys != {(n, m, i) for n in cases for m in expected for i in range(-1, rounds)}:
    raise ValueError((names, modes, len(rows)))
out = csv.writer(sys.stdout, lineterminator='\n')
out.writerow('name,mode,round,length,tokens,accepted,trials,elapsed_s,setup_ms,p95_gap_ms,thermal,sha256'.split(','))
reference = {}
for r in rows:
    name = r['name']
    digest = hashlib.sha256(json.dumps(r['ids'], separators=(',', ':')).encode()).hexdigest()
    if reference.setdefault(name, digest) != digest or (r['length'] == 32640 and digest != archive[name]):
        raise ValueError((name, r['mode'], digest))
    times = r['ms']
    if (len(times) != len(r['ids']) or sorted(times) != times or
            len(times) != r['accepted'] + r['serial'] + r['trials']):
        raise ValueError(name)
    gaps = sorted(b-a for a,b in zip(times, times[1:]))
    p95 = gaps[math.ceil(len(gaps)*0.95)-1] if gaps else ''
    if r['round'] >= 0:
        out.writerow([name, r['mode'], r['round'], r['length'], len(times), r['accepted'], r['trials'],
                      r['elapsed'], r['setupMS'], p95, r['thermal'], digest])

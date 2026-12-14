"""Verify the saved attention trials and rescore without a model."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'energy'))
from score_energy import report

prompts = ['incident-handoff', 'code-review', 'fiction-analysis']
outputs = json.loads((HERE / 'ids.json').read_text())
for name, n in [('mid', 4096), ('upper', 7936)]:
    refs = {}
    for prompt in prompts:
        ids = outputs[f'{n}/{prompt}']
        if len(ids) != 128:
            raise ValueError('Incomplete reference reply')
        refs[prompt] = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
    if n == 4096:
        archive = {r['name']: r['hash'] for r in map(json.loads, (HERE.parent / 'profile/rows.jsonl').read_text().splitlines())
                   if r['context'] == n}
        if archive != refs:
            raise ValueError('4K reply differs from earlier profile')
    report(HERE / (name + '.jsonl'), prompts, 8, [0, 1], refs=refs)


def medians(file, key, trials, expected):
    by_layout = defaultdict(dict)
    with (HERE / file).open() as stream:
        for row in csv.DictReader(stream):
            label = row[key]
            i = int(row['round'] if 'round' in row else row['pair'])
            times = by_layout[int(row.get('context', 32768)), label]
            if i in times or not 0 < float(row['gpu_us']) < float('inf'):
                raise ValueError('Duplicate or invalid GPU trial')
            times[i] = float(row['gpu_us'])
    if set(by_layout) != expected:
        raise ValueError('Missing or unexpected kernel series')
    for (context, label), times in by_layout.items():
        if set(times) != set(range(trials)):
            raise ValueError('Incomplete GPU series')
        print(file, context, label, f'{median(times.values()):.2f} us')


short = (1, 31, 127, 128, 129, 255, 256, 257, 511, 512, 513, 768, 1024, 1025, 1536,
         2048, 3072, 4095, 4096, 4097, 4352, 5120, 6144, 7168, 8191)
long = (8192, 8193, 12288, 16384, 24576, 32640, 32768)
medians('micro.csv', 'layout', 12,
        {(n, mode) for n in short for mode in ('g1', 'g2', 'g4')} |
        {(n, mode) for n in long for mode in ('g4', 'u2', 'u4', 's', 'page')})
medians('bits.csv', 'bits', 20, {(32768, '4'), (32768, '8')})


# All 32K comparisons use the same archived prompts, alternating arm order.
hashes = {row['name']: row['hash'] for row in map(json.loads, (HERE.parent / 'profile/rows.jsonl').read_text().splitlines())
          if row['context'] == 32640 and row['mode'] == 'plain'}
for trial in ('long-prefill.csv', 'banded-first.csv', 'banded-prefill.csv'):
    with (HERE / trial).open() as stream:
        runs = list(csv.DictReader(stream))
    expected = [(str(r + 1), p, arm) for r in range(2) for i, p in enumerate(prompts)
                for arm in (('ref', 'after') if (r + i) % 2 == 0 else ('after', 'ref'))]
    if [(row['round'], row['name'], row['arm']) for row in runs] != expected:
        raise ValueError(f'{trial}: missing or out-of-order pairs')
    for row in runs:
        if hashes[row['name']] != row['sha256']:
            raise ValueError(f"{trial}: reply differs at {row['name']}")
        for field in ('prefill_s', 'first_id_s', 'decode_tps', 'peak_mb'):
            if not 0 < float(row[field]) < float('inf'):
                raise ValueError(f'{trial}: invalid {field}')
    for metric in ('prefill_s', 'first_id_s', 'peak_mb', 'decode_tps'):
        arms = [[float(row[metric]) for row in runs if row['arm'] == arm] for arm in ('ref', 'after')]
        changes = [100 * (b / a - 1) for a, b in zip(*arms, strict=True)]
        print(trial, metric, 'medians', *(round(median(arm), 3) for arm in arms),
              'maxima', *(round(max(arm), 3) for arm in arms),
              'median paired change', f'{median(changes):+.2f}%')


with (HERE / 'banded-chunks.csv').open() as stream:
    rows = list(csv.DictReader(stream))
expected = [(p, min(32640, 512 * (j + 1)), 'ref' if (i + j) % 2 == 0 else 'after')
            for i, p in enumerate(prompts) for j in range(64)]
if [(row['name'], int(row['end']), row['first']) for row in rows] != expected:
    raise ValueError('Incomplete or out-of-order chunk comparison')
for row in rows:
    if len(bytes.fromhex(row['logits_sha256'])) != 32:
        raise ValueError('Invalid last-row logit digest')
    for arm in ('ref', 'after'):
        if not 0 < float(row[arm + '_gpu_ms']) <= float(row[arm + '_ms']) < float('inf'):
            raise ValueError('Invalid chunk timings')
for lo, hi in [(0, 4096), (4096, 16384), (16384, 32640), (0, 32640)]:
    region = [r for r in rows if lo < int(r['end']) <= hi]
    for suffix in ('_ms', '_gpu_ms'):
        a, b = [sum(float(r[arm + suffix]) for r in region) for arm in ('ref', 'after')]
        print(f'{lo}–{hi} {suffix[1:]} summed over {len(region)} chunks: {a:.2f} -> {b:.2f} ({100 * (b / a - 1):+.2f}%)')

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

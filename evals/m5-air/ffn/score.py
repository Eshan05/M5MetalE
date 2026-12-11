"""Rescore the archived decode and kernel comparisons without loading a model."""
import csv
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'energy'))
from score_energy import report


def kernels(file, rounds, variants, unit):
    with (HERE / file).open() as stream:
        rows = list(csv.DictReader(stream))
    values = {(int(row['round']), int(row['variant'])): float(row[unit]) for row in rows}
    expected = {(r, m) for r in range(rounds) for m in range(variants)}
    if (values.keys() != expected or len(rows) != len(expected)
            or not all(0 < v < float('inf') for v in values.values())):
        raise ValueError(f'Incomplete or invalid series in {file}')
    for mode in range(variants):
        value = median(values[r, mode] for r in range(rounds))
        print(file, mode, f'{value:.4f}', unit)


if __name__ == '__main__':
    profile = (HERE.parent / 'profile/rows.jsonl').read_text().splitlines()
    for length, pairs in [(4096, 6), (32640, 10)]:
        refs = {r['name']: r['hash'] for r in map(json.loads, profile) if r['context'] == length}
        report(HERE / f'{length}.jsonl', ['incident-handoff', 'code-review', 'fiction-analysis'],
               pairs, [0, 1], refs=refs)
    kernels('normalization.csv', 24, 3, 'gpu_us')
    kernels('weights.csv', 32, 4, 'gpu_ms')

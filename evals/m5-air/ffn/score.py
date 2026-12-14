"""Rescore the archived decode and kernel comparisons without loading a model."""
import csv
import json
import sys
from itertools import accumulate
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


def series(file, fields):
    with (HERE / file).open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in fields:
            row[key] = float(row[key])
            if not 0 < row[key] < float('inf'):
                raise ValueError(f'{file}: invalid {key}')
    return rows


def prefill():
    sizes = [2, 33, 65, 96, 97, 128, 129, 192, 201, 247, 288, 320, 321, 384, 391, 448, 480, 511, 512]
    samples = series('swiglu.csv', ['separate_ms', 'fused_ms'])
    if [(int(r['tokens']), int(r['round']), r['first']) for r in samples] != [
            (m, j, 'fused' if j % 2 == 0 else 'separate') for m in sizes for j in range(1, 13)]:
        raise ValueError('Incomplete or reordered SwiGLU timings')
    for m in sizes:
        group = [r for r in samples if int(r['tokens']) == m]
        a, b = [median(r[k] for r in group) for k in ('separate_ms', 'fused_ms')]
        print(f'{m} tokens: {a:.4f} -> {b:.4f} ms, {100 * (b / a - 1):+.2f}%')

    chunks = series('swiglu-chunks.csv', ['ref_ms', 'after_ms', 'ref_gpu_ms', 'after_gpu_ms'])
    baseline = series('../attention/banded-chunks.csv', [])
    for row, old in zip(chunks, baseline, strict=True):
        if any(row[k] != old[k] for k in ('name', 'end', 'first', 'logits_sha256')):
            raise ValueError('Chunk schedule or last-row logit mismatch')
    if len(chunks) != 192:
        raise ValueError('Incomplete chunk comparison')
    for metric in ['ms', 'gpu_ms']:
        a, b = [[r[f'{arm}_{metric}'] for r in chunks] for arm in ('ref', 'after')]
        print(metric, sum(y < x for x, y in zip(a, b)), 'wins, summed change',
              f'{100 * (sum(b) / sum(a) - 1):+.2f}%')

    boundaries = series('swiglu-boundaries.csv', [])
    sizes = (1, 2, 31, 32, 33, 64, 65, 95, 96, 97, 98, 127, 128, 129, 160, 191, 192, 224, 255, 256,
             257, 288, 320, 321, 352, 353, 384, 385, 416, 417, 448, 449, 480, 481, 511, 512, 513, 97, 96, 1)
    names = list(dict.fromkeys(r['name'] for r in baseline))
    schedule = [(name, end) for i, name in enumerate(names)
                for end in accumulate(sizes if i % 2 == 0 else sizes[::-1])]
    if ([(r['name'], int(r['end'])) for r in boundaries] != schedule
            or any(len(bytes.fromhex(r['logits_sha256'])) != 32 for r in boundaries)):
        raise ValueError('Incomplete or invalid prefill boundary comparison')

    metrics = ['prefill_s', 'first_id_s', 'peak_mb', 'decode_tps']
    runs = series('swiglu-prefill.csv', metrics)
    expected = series('../attention/banded-prefill.csv', [])
    for row, old in zip(runs, expected, strict=True):
        if any(row[k] != old[k] for k in ('round', 'name', 'arm', 'sha256')):
            raise ValueError('Trial order or generated tokens changed')
    if len(runs) != 12:
        raise ValueError('Incomplete reply comparison')
    for key in metrics:
        a, b = [[r[key] for r in runs if r['arm'] == arm] for arm in ('ref', 'after')]
        change = median(100 * (y / x - 1) for x, y in zip(a, b, strict=True))
        print(key, 'medians', round(median(a), 3), round(median(b), 3),
              'maxima', round(max(a), 3), round(max(b), 3), f'paired median {change:+.2f}%')


if __name__ == '__main__':
    profile = (HERE.parent / 'profile/rows.jsonl').read_text().splitlines()
    for length, pairs in [(4096, 6), (32640, 10)]:
        refs = {r['name']: r['hash'] for r in map(json.loads, profile) if r['context'] == length}
        report(HERE / f'{length}.jsonl', ['incident-handoff', 'code-review', 'fiction-analysis'],
               pairs, [0, 1], refs=refs)
    kernels('normalization.csv', 24, 3, 'gpu_us')
    kernels('weights.csv', 32, 4, 'gpu_ms')
    prefill()

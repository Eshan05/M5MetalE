"""Rescore paired decode measurements. Uses only the standard library."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

HERE = Path(__file__).resolve().parent


def summary(rows):
    tokens = sum(r['tokens'] for r in rows)
    wall = sum(r['wall'] for r in rows)
    energy = sum(r['gpuMJ'] for r in rows)
    gaps = sorted(g for r in rows for g in r['gapsUS'])
    return (tokens / wall, energy / tokens, energy / 1000 / sum(r['meter'] for r in rows),
            gaps[math.ceil(.95 * len(gaps)) - 1] / 1000, sum(r['dramMJ'] for r in rows) / tokens)


def effects(blocks):
    # Consecutive forward and reverse pairs share a block. Preserve prompt counts.
    def changes(sample):
        t0, t1, e0, e1 = map(sum, zip(*sample))
        return 100 * (t0 / t1 - 1), 100 * (1 - e1 / e0)
    rng = Random(24)
    observed = changes([b for group in blocks.values() for b in group])
    samples = [changes([x for group in blocks.values() for x in rng.choices(group, k=len(group))])
               for _ in range(5000)]
    for label, point, values in zip(('Speed gain', 'GPU energy saved'), observed, zip(*samples)):
        ordered = sorted(values)
        print(f'{label} {point:+.2f}% [{ordered[125]:+.2f}, {ordered[4874]:+.2f}]')


def report(path, prompts, rounds, modes, *, refs=None, compare_all=False):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    bykey = {(r['prompt'], r['pair'], r['mode']): r for r in data}
    expected = {(p, i, m) for p in prompts for i in range(rounds) for m in modes}
    if set(bykey) != expected or len(data) != len(expected):
        raise ValueError('Missing, duplicate or unexpected trials')
    if refs is None:
        refs = {r['name']: r['hash'] for r in map(json.loads, (HERE.parent / 'profile/rows.jsonl').read_text().splitlines())
                if r['context'] == 32640}
    for r in data:
        if (r['tokens'] != 128 or len(r['gapsUS']) != 127 or r['digest'] != refs[r['prompt']]
                or min(r['wall'], r['meter'], r['gpuMJ']) <= 0):
            raise ValueError('Invalid run or changed output')
    print(path.name, 'mode, tok/s, GPU mJ/token, GPU W, p95 gap ms, DRAM mJ/token')
    for p in [*prompts, 'pooled'] if len(prompts) > 1 else prompts:
        group = [r for r in data if p == 'pooled' or p == r['prompt']]
        for m in modes:
            print(p, m, *(f'{x:.2f}' for x in summary([r for r in group if r['mode'] == m])))
        if len(modes) != 2 and not compare_all:
            continue
        for candidate in modes[1:]:
            if len(modes) > 2:
                print(f'Mode {candidate} vs {modes[0]}')
            blocks = defaultdict(list)
            for q in prompts if p == 'pooled' else [p]:
                for i in range(0, rounds, 2):
                    blocks[q].append([sum(bykey[q, j, m][key] for j in (i, i + 1))
                                      for key in ('wall', 'gpuMJ') for m in (modes[0], candidate)])
            effects(blocks)
            if path.name == 'unpack.jsonl' and p == 'pooled':
                pairs = [b for group in blocks.values() for b in group]
                t0, t1 = map(sum, zip(*(b[:2] for b in pairs)))
                gains = [100 * ((t0 - a) / (t1 - b) - 1) for a, b, _, _ in pairs]
                print(f'Omit one two-round block: {min(gains):+.2f}% to {max(gains):+.2f}%')


def unpack_screen():
    """The CSV records round, variant, GPU milliseconds and thermal state."""
    with (HERE / 'unpack.csv').open() as f:
        samples = list(csv.reader(f))
    times = {(int(i), int(m)): float(ms) for i, m, ms, _ in samples}
    if (len(samples) != 216 or set(times) != {(i, m) for i in range(36) for m in range(6)}
            or any(not math.isfinite(ms) or ms <= 0 for ms in times.values())):
        raise ValueError('Invalid unpacking screen')
    print('unpack.csv mode, median GPU ms, wins over mode 0')
    for m in range(6):
        print(m, f'{median(times[i, m] for i in range(36)):.4f}',
              sum(times[i, m] < times[i, 0] for i in range(36)))


if __name__ == '__main__':
    report(HERE / 'screen.jsonl', ['incident-handoff'], 8, [0, 1, 2, 4, 6])
    report(HERE / 'confirm.jsonl', ['code-review', 'fiction-analysis'], 16, [0, 5])
    report(HERE / 'endurance.jsonl', ['fiction-analysis'], 64, [0, 5])

    report(HERE / 'fused-screen.jsonl', ['incident-handoff'], 6, list(range(6)))
    report(HERE / 'fused-queue.jsonl', ['incident-handoff'], 8, [0, 6])
    report(HERE / 'fused-verify.jsonl', ['code-review', 'fiction-analysis'], 8,
           [0, 1, 2, 4], compare_all=True)
    report(HERE / 'fused-follow.jsonl', ['fiction-analysis'], 24, [0, 4])
    unpack_screen()
    report(HERE / 'unpack.jsonl', ['incident-handoff', 'code-review', 'fiction-analysis'], 8, [0, 1])

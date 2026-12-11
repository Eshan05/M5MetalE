"""Check raw timings, emitted IDs and coverage before estimating stage costs."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
NAMES = ('incident-handoff', 'code-review', 'fiction-analysis')
MODES = ('plain', 'whole', 'split')


def stage(x):
    name = x['label']
    if name in ('gemv_nvfp4_s1', 'gemv_nvfp4_s2'):
        if x['rows'] == 128000:
            return 'head'
        if x['rows'] == 2048:
            return 'ffn_down' if x['cols'] == 7680 else 'out_proj'
    if name.startswith('attention_'):
        return 'full_kv' if x['layer'] % 4 == 2 else 'sliding_kv'
    if name.startswith('rms_'):
        return 'norm'
    return {'whole': 'whole', 'gemv_nvfp4_swiglu': 'ffn_up', 'gemv_nvfp4_swiglu_pair': 'ffn_up',
            'gemv_nvfp4_s2': 'conv_in',
            'project_qkvg': 'qkvg', 'prepare_qkv': 'other', 'conv_chunk': 'other',
            'argmax_logit_tiles': 'other', 'argmax_reduce_tiles': 'other'}[name]


def summarize(raw):
    expected = {r['name']: r['digest'] for r in map(json.loads, (HERE.parent / 'decode.jsonl').read_text().splitlines())}
    seen = {}
    for r in map(json.loads, raw):
        key = r['name'], r['context']
        ids = r.pop('generated')
        digest = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
        if len(ids) != 128 or digest != seen.setdefault(key, digest):
            raise ValueError(f'Output changed for {key}')
        if r['context'] == 32640 and digest != expected[key[0]]:
            raise ValueError(f'Archived ID mismatch for {key}')
        labels, us = r.pop('labels'), r.pop('us')
        if len(labels) != len(us) or any(not 0 < t < float('inf') for t in us) or r['clockRatio'] != 1:
            raise ValueError(f'Invalid GPU counters for {key}')
        r.pop('tokenTimes')
        r.update(hash=digest, samples=len(us))
        if r['mode'] != 'plain':
            visits, totals = defaultdict(set), Counter()
            for x, t in zip(labels, us):
                visits[x['layer']].add(x['step'])
                totals[x['layer'], stage(x)] += t
            if (set(visits) != set(range(25)) or min(map(len, visits.values())) < 5
                    or sum(map(len, visits.values())) != 128 or set.union(*visits.values()) != set(range(128))):
                raise ValueError(f'Incomplete coverage for {key}')
            ms = Counter()
            for (layer, label), t in totals.items():
                ms[label] += t / (1000 * len(visits[layer]))
            r['ms'] = dict(ms)
        yield r


def report(rows):
    for n in sorted(set(r['context'] for r in rows)):
        for mode in MODES:
            group = [r for r in rows if r['context'] == n and r['mode'] == mode]
            gpu = mean(r['gpu'] for r in group) * 1000 / 128
            print(n, mode, f"{gpu:.4f} GPU ms/token, {128 / mean(r['time'] for r in group):.2f} tok/s")
            for label in sorted(group[0].get('ms', {})):
                print(f"  {label} {mean(r['ms'][label] for r in group):.4f} ms")


if __name__ == '__main__':
    if len(sys.argv) == 1:
        report(list(map(json.loads, (HERE / 'rows.jsonl').read_text().splitlines())))
    else:
        directory = Path(sys.argv[1])
        with (directory / 'profile.jsonl').open() as raw:
            rows = list(summarize(raw))
        smoke = '--smoke' in sys.argv[2:]
        required = Counter((name, n, mode, i) for name in (NAMES[:1] if smoke else NAMES)
                           for n in ((4096,) if smoke else (4096, 32640))
                           for mode in MODES for i in range(-1, 1 if smoke else 4))
        if Counter((r['name'], r['context'], r['mode'], r['round']) for r in rows) != required:
            raise ValueError('Missing or duplicate measurements')
        measured = [r for r in rows if r['round'] >= 0]
        report(measured)
        with (directory / 'scored.jsonl').open('x') as output:
            for row in measured:
                print(json.dumps(row, separators=(',', ':')), file=output)

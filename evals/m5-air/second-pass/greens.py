"""Validate coverage, parity and timing of the three M5 experiments."""
import csv
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def series(rows, key):
    nums = sorted(float(x[key]) for x in rows)
    assert all(isfinite(v) for v in nums)
    return median(nums), nums[ceil(.95 * len(nums)) - 1], nums[-1]


def groups(rows, *keys):
    index = defaultdict(list)
    for row in rows:
        index[tuple(row[k] for k in keys)].append(row)
    return index


def unique(rows, length, *keys):
    assert len(rows) == len(groups(rows, *keys)) == length, (keys, len(rows), length)


def cooperative():
    assert (root / 'cooperative.txt').read_text().splitlines()[1:] == [
        f'{k} compiled' for k in ('destination', 'left_input', 'right_input')]
    rows = read("direct")
    unique(rows, 1224, 'projection', 'tokens', 'round', 'tile')
    assert all(r['match'] == '1' and float(r['gpu_ms']) > 0 for r in rows)
    pairs = groups(rows, 'projection', 'tokens')
    assert set(pairs) == {(op, str(n)) for op in ['gate', 'down'] for n in [127, 247, 512]}
    for key, batch in pairs.items():
        by_tile = groups(batch, 'tile')
        assert len(by_tile) == 17 and all(len(g) == 12 for g in by_tile.values())
        times = {t: series(v, 'gpu_ms')[0] for (t,), v in by_tile.items()}
        control, = [t for t in times if t.endswith("b0")]
        baseline = times.pop(control)
        best = min(times, key=times.get)
        print(*key, "staged %.3f direct %.3f ms" % (baseline, times[best]), best)


def vocabulary():
    rows = read('head')
    unique(rows, 224, 'fixture', 'step', 'block')
    assert all(int(r['missed_winner']) == 0 and float(r['max_excess']) <= 0 for r in rows)
    assert {r['block'] for r in rows} == {'2048','128','32','16'}
    for (block,), batch in groups(rows, 'block').items():
        assert len(batch) == 56
        print("block", block, "median/p95/max rows", series(batch, 'padded_survivors'))
    ids = {(r['fixture'],r['step']): (r['bf16_id'], r['fast_id']) for r in rows}
    print("different NVFP4 winners", sum(b != q for b,q in ids.values()), "of", len(ids))
    assert len(ids) == 56 and all(ids[r['fixture'],r['step']] == (r['bf16_id'],r['fast_id']) for r in rows)
    data = read('gather')
    unique(data, 1008, 'fixture', 'step', 'round', 'mode')
    for (p,t,i), triple in groups(data,'fixture','step','round').items():
        bf, q, filt = sorted(triple, key=lambda r:r['mode'])
        assert [bf['mode'],q['mode'],filt['mode']] == ['0','1','2']
        assert (bf['id'], q['id']) == ids[p,t]
        assert (bf['id'], bf['score_bits']) == (filt['id'], filt['score_bits'])
        assert 0 < int(filt['candidates']) <= 128000
    for (mode,), samples in groups(data, 'mode').items():
        print(['BF16','NVFP4','filter'][int(mode)], 'GPU, wall ms (median/p95/max)',
              series(samples,'gpu_ms'), series(samples,'wall_ms'))
        if mode == '2':
            print('BF16 rescored',series(samples,'candidates'))


def streaming():
    cases = read('audio/parity')
    unique(cases,192,'input','chunk','known')
    timed = read('audio/times')
    unique(timed,108,'input','known','chunk','round')
    for r in cases + timed:
        assert int(r['different']) == 0 and float(r['max_abs']) == 0, r
    oracle = root/'audio/oracle.txt'
    hashes = dict(line.split() for line in oracle.read_text().splitlines())
    assert len(hashes) == 12 and all(len(bytes.fromhex(h)) == 32 for h in hashes.values())
    assert set(hashes) <= {r['input'] for r in cases}
    assert oracle.read_bytes() == (Path(__file__).resolve().parent/'audio/oracle.txt').read_bytes()
    for key, samples in groups(timed,'input','known','chunk').items():
        batch = [r for r in samples if int(r['round']) >= 0]
        assert len(batch) == 8
        print(*key, "offline, total, simulated drain ms", *[
            round(series(batch,k)[0],2) for k in ('offline_ms','stream_ms','drained_ms')])


cooperative()
vocabulary()
streaming()

"""Reconcile the isolated measurements. Negative time changes are improvements."""
import csv
from itertools import product
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def load(name, columns, axes):
    with (root / (name + ".csv")).open() as file:
        rows = list(csv.DictReader(file))
    index = {tuple(row[c] for c in columns.split()): row for row in rows}
    assert len(rows) == len(index) and set(index) == set(product(*[map(str, a) for a in axes]))
    return index


def change(pairs):
    return 100 * median(b / a - 1 for a, b in pairs)


lengths = [257, 513, 4096, 8191, 8192, 16384, 32643, 32768]
for run in ('a', 'b'):
    rows = load('lanes-' + run, 'positions round variant',
                [lengths, range(24), ['current', 'factors', 'state']])
    assert all(int(r['neq']) == 0 and float(r['maxAbs']) == 0 for r in rows.values())
    print('SIMD', run, 'positions, factors %, state %, state wins, six-dispatch saving (us)')
    for n in lengths:
        def pairs(mode):
            return [tuple(float(rows[str(n), str(i), m]['us']) for m in ('current', mode))
                    for i in range(24)]
        times = pairs('state')
        print(n, round(change(pairs('factors')), 2), round(change(times), 2),
              sum(y < x for x, y in times), round(6 * median(x-y for x, y in times), 2))

prompts = ['incident-handoff', 'code-review', 'fiction-analysis']
kv = load('kv', 'prompt full_layer kind', [prompts, range(6), 'KV'])
assert all(int(r['raw']) == 32640 * 4 * 136 for r in kv.values())
print('KV average MB, savings % for entropy model, packing, zlib, transpose+zlib')
for kind in ('K', 'V', 'KV', 'K4', *prompts):
    def total(field):
        return sum(int(r[field]) for (case, layer, item), r in kv.items()
                   if case == kind or item + layer == kind or (kind in ('K','V','KV') and item in kind))
    raw = total('raw')
    sizes = [total('code_floor') + total('scale_floor'), total('range_est'),
             total('zlib64'), total('columns64')]
    print(kind, round(raw / (1 if kind in prompts else 3) / 1e6, 3),
          *[round(100 * (1 - n / raw), 2) for n in sizes])

modes = ['serialAB', 'concurrentAB', 'serialBA', 'concurrentBA']
for run in ('a', 'b'):
    rows = load('overlap-' + run, 'prefill peer layer round mode',
                [[128,256,512], [0,8192,32768], [0,12,23], range(12), modes])
    print('Concurrency', run, 'rows, peer, then GPU %, wall %, wall wins for AB and BA')
    for n in [128,256,512]:
        for peer in [0,8192,32768]:
            out = [n,peer]
            for order in ('AB', 'BA'):
                for key in ('gpu_us', 'wall_us'):
                    pairs = [tuple(float(rows[str(n),str(peer),str(layer),str(r),mode+order][key])
                                   for mode in ('serial','concurrent'))
                             for layer in [0,12,23] for r in range(12)]
                    out.append(round(change(pairs),2))
                out.append(sum(y < x for x,y in pairs))
            print(*out)

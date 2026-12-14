"""Check completeness, greedy IDs and mutable state before reporting paired results."""
import json
import math
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
references = {}


def p95(measurements):
    return sorted(measurements)[math.ceil(.95 * len(measurements)) - 1] / 1e6


def report(name, cases, pairs, steps=None):
    burst = steps is None
    key = "kind" if burst else "shape"
    data = [json.loads(line) for line in (root / (name + ".jsonl")).read_text().splitlines()]
    assert len(data) == len(cases) * (pairs + 1) * 2
    for case in cases:
        rows = [r for r in data if r[key] == case]
        assert len(rows) == (pairs + 1) * 2
        n = len(rows[0]["lengths"])
        for r in rows:
            assert r["lengths"] == rows[0]["lengths"]
            if burst:
                assert list(map(len, r["ns"])) == list(map(len, r["tokens"]))
                assert r["limits"] == rows[0]["limits"] and r["active"] == rows[0]["active"]
                assert max(r["active"]) == 4 and r["elapsed"] >= max(t[-1] for t in r["ns"])
                if case == "refill":
                    assert len(r["tokens"][1]) == 8
            else:
                assert len(r["ns"]) == steps and len(r["tokens"]) == n * steps
                assert len(r["state"]) == 64 and min(r["ns"]) > 0
            signature = (r["tokens"], r.get("state"))
            assert references.setdefault((case, steps), signature) == signature
        ratios = []
        for i in range(-1, pairs):
            a, b = rows[2*i+2:2*i+4]
            assert a["round"] == b["round"] == i and (a["order"], b["order"]) == (0, 1)
            assert {a["variant"], b["variant"]} == {"control", "batch"}
            if i < 0:
                continue
            if a["variant"] == "batch":
                a, b = b, a
            ratios.append(a["elapsed"] / b["elapsed"] if burst else sum(a["ns"]) / sum(b["ns"]))
        rows = rows[2:]
        assert sum(r["order"] for r in rows if r["variant"] == "control") == pairs // 2
        print(name, case, "thermal", sorted({r["thermal"] for r in rows}),
              "paired %+.2f%%" % (100 * (median(ratios) - 1)), sum(x > 1 for x in ratios), "/", pairs)
        for arm in ("control", "batch"):
            values = [r for r in rows if r["variant"] == arm]
            if burst:
                rates = [1e9 * sum(map(len, r["tokens"])) / r["elapsed"] for r in values]
                gaps = [p95([b-a for r in values for a, b in zip(r["ns"][i], r["ns"][i][1:])])
                        for i in range(n)]
            else:
                rates = [1e9 * n * steps / sum(r["ns"]) for r in values]
                gaps = [p95([t for r in values for t in r["ns"]])]
            print(" ", arm, "%.2f tok/s" % median(rates), "p95 ms", [round(t, 2) for t in gaps])


report("full", range(6), 8, 48)
report("combo", range(6), 8, 48)
report("burst", ["short", "refill"], 8)
report("repeat", [1], 12, 64)
report("long", [6], 8, 128)

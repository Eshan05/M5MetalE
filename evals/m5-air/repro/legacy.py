"""The early 32K runs count 127 intervals between 128 tokens per request."""
from collections import Counter
from statistics import median

from report import percentile


def decode(rows):
    return sum(r["eval_count"] - 1 for r in rows) / sum(r["last"] - r["first"] for r in rows)


def stats(rows):
    gaps = [b-a for r in rows for a,b in zip(r["times"], r["times"][1:])]
    return dict(n=len(rows), rate=decode(rows), start=rows[0]["start"],
                end=rows[-1]["start"] + rows[-1]["wall"], p50ms=1e3*median(gaps),
                p95ms=1e3*percentile(gaps), p99ms=1e3*percentile(gaps, .99),
                worstMS=1e3*max(gaps), over50=sum(t > .05 for t in gaps),
                thermal=dict(Counter(r["thermal"] for r in rows)))


def compare(arm, records, raw, case, run):
    warm, *rows = records
    assert warm["idx"] == -1 and rows
    assert all(r["idx"] == i and r["eval_count"] == 128 and r["prompt_eval_count"] == 32640
               and r["last"] > r["first"] and len(r["times"]) == 128
               and r["last"] == r["times"][-1] and r["first"] == r["times"][0]
               for i, r in enumerate(rows))
    result = stats(rows)
    end = result["end"]
    assert rows[-1]["start"] < 900 <= end
    rates = [decode([r]) for r in rows]
    result.update(tokens=len(rows)*128, wallRate=128*len(rows)/end, warmRate=decode([warm]),
                  medianFirstMS=1e3*median(x["first"] for x in rows),
                  minRequest=min(rates), maxRequest=max(rates))
    result["intervals"] = [stats([r for r in rows if i <= r["start"] < i+60])
                           for i in range(0, 900, 60)]
    for k in (60, 180):
        first = decode([r for r in rows if r["start"] < k])
        last = decode([r for r in rows if r["start"] >= 900-k])
        result[str(k)] = dict(first=first, last=last, drop=100*(1-last/first))
    if arm == "oll":
        result["internalRate"] = 128e9*len(rows)/sum(r["eval_duration"] for r in rows)
        result["cache"] = dict(Counter(map(int, raw("cache.json"))))
        assert sum(result["cache"].values()) == len(rows)+1
        result["answers"] = len(set(r["text"] for r in rows))
        result["passCount"] = sum(run.passes(case, r["text"]) for r in rows)
        result["doneReasons"] = dict(Counter(r["done_reason"] for r in rows))
        return result

    assert all(r["cacheLength"] == 32767 and len(r["generated"]) == 128 for r in rows)
    seq = Counter(tuple(r["generated"]) for r in rows)
    tok = run.tokenizer()
    prior = next(v["generated"] for v in raw("prior.jsonl") if v["name"] == case["name"])
    result["answers"] = len(seq)
    result["passCount"] = sum(n for ids,n in seq.items() if run.passes(case, run.decode(ids, tok)))
    result["example"] = run.decode(next(iter(seq)), tok)
    result["sameAsPrior"] = seq[tuple(prior)]
    gpu = [(b-a,g) for r in rows for a,b,g in zip(r["times"], r["times"][1:], r["gpu"][1:])]
    times = [g for _,g in gpu]
    result["gpu"] = dict(share=sum(times)/sum(t for t,_ in gpu), p50ms=1e3*median(times),
                         p95ms=1e3*percentile(times), gpuOver50=sum(g > .05 for g in times),
                         medianResidualMS=1e3*median(t-g for t,g in gpu))
    for key, interval in (("first", result["intervals"][0]), ("last", result["intervals"][-1])):
        values = [g for r in rows if interval["start"] <= r["start"] < interval["end"]
                  for g in r["gpu"][1:]]
        result["gpu"][key+"MedianMS"] = 1e3*median(values)
    old = raw("first18.json")
    result["identicalTo18"] = seq[tuple(old["generated"])]
    result["lastTen"] = decode([r for r in rows if r["start"] >= 300])
    add_counters(result, rows, raw("states.jsonl"))
    return result


def add_counters(result, rows, samples):
    # The first observation after the warmup write is the historical alignment point.
    start = next(r["t"] for r in samples if r["size"] > 0)

    def window(a, b):
        group = [r for r in samples if a+1 <= r["t"]-start < b]
        ph = Counter()
        for r in group:
            ph.update(r["ph"])
        active = {k:v for k,v in ph.items() if k.startswith("P") and v}
        duration = sum(active.values())
        replies = [x for x in rows if a <= x["start"] < b]
        joules = sum(r["energy"]["GPU EnergynJ"] for r in group)/1e9
        return dict(n=len(group), orderedStates={k:round(v/duration,4) for k,v in active.items()},
                    dominant=max(active, key=active.get),
                    weightedIndex=sum(int(k[1:])*v for k,v in active.items())/duration,
                    gpuWatts=joules/(group[-1]["t"]-group[0]["t"]+1), decode=decode(replies),
                    gpuMedianMS=median(g for x in replies for g in x["gpu"][1:])*1000)

    result["monitors"] = [window(i,i+60) for i in range(0,900,60)]
    result["sampleMedianMS"] = 1000*median(x["sampling"] for x in samples)
    result["monitoredGPU"] = window(0,900)

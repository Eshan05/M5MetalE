"""Validate a completed 15-minute replay. Optionally align one-second device counters."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from report import percentile, rows


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def summarize(group):
    tokens = 128 * len(group)
    gaps = [1000 * (y - x) for r in group for x, y in zip(r["times"], r["times"][1:])]
    gpu = sum(r["gpuSeconds"] for r in group)
    dt = sum(r["last"] - r["first"] for r in group)
    start = group[0]["start"]
    end = group[-1]["start"] + group[-1]["wall"]
    return dict(start=start, end=end, n=len(group), tokens=tokens, rate=len(gaps) / dt,
                wallRate=tokens / (end - start), p50ms=median(gaps), p95ms=percentile(gaps),
                p99ms=percentile(gaps, .99), worstMS=max(gaps), over50=sum(g > 50 for g in gaps),
                thermal=dict(Counter(r["thermal"] for r in group)), gpuMsPerToken=1000 * gpu / tokens,
                gpuSeconds=gpu, peakMB=max(r["peakMB"] for r in group))


def add_device(stats, samples):
    # The counter reader runs separately and records bytes written to the log.
    # Take only complete sampling intervals after warmup and before the end.
    start = next(s["t"] for s in samples if s["size"] > 0)
    slices = [(a, b) for a, b in zip(samples, samples[1:])
              if a["t"] - start >= stats["start"] and b["t"] - start <= stats["end"]]
    if not slices:
        return
    dt = sum(b["t"] - a["t"] for a, b in slices)
    state = Counter()
    for _, b in slices:
        state.update(b["ph"])
    mj = sum(b["energy"]["GPUmJ"] for _, b in slices)
    nj = sum(b["energy"]["GPU EnergynJ"] for _, b in slices)
    stats["device"] = dict(seconds=dt, dominantState=state.most_common(1)[0][0],
                           gpuW=mj / (1000 * dt), gpuMillijoulesPerToken=mj / (dt * stats["wallRate"]),
                           gpuCounterDisagreement=abs(1 - nj / (mj * 1e6)),
                           dramW=sum(b["energy"]["DRAMmJ"] for _, b in slices) / (1000 * dt))


def score(path, counters=None):
    with path.open() as f:
        warm, *data = map(json.loads, f)
    if warm["idx"] != -1 or not data:
        raise ValueError("Missing warmup or timed replies")
    reference, = {r["digest"] for r in rows("decode") if r["name"] == "fiction-analysis"}
    for i, r in enumerate(data):
        if (r["idx"] != i or r["cacheLength"] != 32767 or r["prompt_eval_count"] != 32640
                or r["eval_count"] != 128 or len(r["times"]) != 128 or len(r["generated"]) != 128
                or not (r["last"] > r["first"] > 0) or r["first"] != r["times"][0]
                or r["last"] != r["times"][-1] or r["times"] != sorted(r["times"])
                or not math.isfinite(r["wall"]) or r["gpuSeconds"] <= 0):
            raise ValueError(f"Malformed row {i}")
    out = summarize(data)
    if out["end"] < 900 or data[-1]["start"] >= 900:
        raise ValueError("Expected exactly the completed 900-second run")
    out.update(warmRate=127 / (warm["last"] - warm["first"]), expectedSHA256=reference,
               matchingReplies=sum(digest(r["generated"]) == reference for r in data))
    # Stream covers 127 inter-token gaps. GPU durations include all 128 predictions.
    rates = [127 / (r["last"] - r["first"]) for r in data]
    fastest = data[rates.index(max(rates))]
    out["replyRates"] = dict(peak=max(rates), index=fastest["idx"],
                             streamSeconds=fastest["last"] - fastest["first"],
                             gpuSeconds=fastest["gpuSeconds"], wallSeconds=fastest["wall"],
                             streamAt100=sum(rate >= 100 for rate in rates),
                             gpuAt100=sum(128 / r["gpuSeconds"] >= 100 for r in data))
    minutes = [summarize([r for r in data if m <= r["start"] < m + 60]) for m in range(0, 900, 60)]
    # Keep one consistent post-warmup interval even when thermal-state labels
    # differ between runs. Both device power and resets use the same window.
    tail = summarize([r for r in data if r["start"] >= 300])
    out["finalTenMinutes"] = tail
    out["slowestMinuteDropPercent"] = 100 * (1 - min(m["rate"] for m in minutes) / minutes[0]["rate"])
    if counters:
        with counters.open() as stream:
            samples = list(map(json.loads, stream))
        for stats in [out, tail, *minutes]:
            add_device(stats, samples)
    for length in (60, 180):
        first = summarize([r for r in data if r["start"] < length])["rate"]
        last = summarize([r for r in data if r["start"] >= 900 - length])["rate"]
        out[str(length)] = dict(first=first, last=last, drop=100 * (1 - last / first))
    out["minutes"] = minutes
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--counters", type=Path)
    args = parser.parse_args()
    result = score(args.replay, args.counters)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["matchingReplies"] != result["n"]:
        raise SystemExit("Generated IDs differ from the saved reference")

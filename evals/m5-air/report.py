"""Recalculate the M5 Air tables offline from a regenerated or archived report directory."""
from collections import defaultdict
import csv
import json
import math
import subprocess
from pathlib import Path
from statistics import harmonic_mean, mean, median

HERE = Path(__file__).resolve().parent
REVISION = "b942557a59806256f9ea1a4a624ca116a84a4680"


def extract(name):
    if HERE is not None:
        return (HERE / name).read_text()
    # Read the complete pre-cleanup snapshot without checking it out.
    try:
        return subprocess.check_output(
            ["git", "show", f"{REVISION}:evals/m5-air/{name}"],
            cwd=Path(__file__).resolve().parent, text=True, stderr=subprocess.PIPE,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Cannot read {name} at {REVISION[:7]}. "
                         "Use a clone with that revision or supply the output directory of repro/rebuild.py.") from exc


def rows(name):
    return list(map(json.loads, extract(name + ".jsonl").splitlines()))


def percentile(values, p=.95):
    v = sorted(values)
    return v[math.ceil(p * len(v)) - 1]


def pairs(data, key, arm, left, right):
    groups = defaultdict(dict)
    for row in data:
        status = groups[tuple(row[k] for k in key)]
        assert row[arm] not in status
        status[row[arm]] = row
    return [(g[left], g[right]) for g in groups.values()]


def text():
    blocks = rows("cli")
    for head in ("nvfp4", "bf16"):
        turns = [s for b in blocks if b["head"] == head for s in b["samples"]]
        assert len(turns) == 10 and all(t["cached"] == 0 and t["streamed"] == 128 for t in turns)
        print("CLI", head, "tok/s %.2f, median first %.2f ms, peak %.0f MB, warmup matches %d/10" %
              (harmonic_mean(t["tok_s"] for t in turns), median(t["first_ms"] for t in turns),
               max(t["peak_worker_mb"] for t in turns), sum(t["matches_warmup"] for t in turns)))
    data = rows("decode")
    ab = pairs(data, ["name", "round"], "mode", "serial", "both")
    assert len(ab) == 24 and all(a["digest"] == b["digest"] and a["tokens"] == b["tokens"] == 128
                                for a, b in ab)
    print("32K identical pairs", len(ab), "prepared faster", sum(a["time"] > b["time"] for a, b in ab))
    for mode in ["serial", "both"]:
        group = [r for r in data if r["mode"] == mode]
        print("32K", mode, "tok/s %.2f, p95 gap %.2f ms, GPU %.2f%% of elapsed" %
              (sum(r["tokens"] for r in group) / sum(r["time"] for r in group),
               percentile(g for r in group for g in r["gapsUS"]) / 1000,
               100 * sum(r["gpu"] for r in group) / sum(r["time"] for r in group)))
    replay = rows("prepared")
    print("Fresh replay", len(replay), "cases, peak MB %.1f" % max(r["peakMB"] for r in replay))
    for r in replay:
        if len(r["generated"]) == 128:
            print(r["name"], "%.2f tok/s, %.2f ms p95" % (r["decodeRate"], r["p95TokenMS"]))
    for name in ("metal", "ollama", "prepared", "fused", "four", "four-retry", "unpack", "unpack-nominal"):
        e = json.loads(extract(name + "-endurance.json"))
        print("Endurance", name, "%.2f tok/s, %.2f wall, %.2f ms p95, %.2f to %.2f tok/s" %
              (e["rate"], e["wallRate"], e["p95ms"], e["60"]["first"], e["60"]["last"]))
        rates = [m["rate"] for m in e["minutes"]]
        print("  Slowest minute %.2f tok/s, %d/%d minutes at 100+ tok/s" %
              (min(rates), sum(r >= 100 for r in rates), len(rates)))


def http():
    samples = [r for r in rows("http") if r["case"] != "warmup"]
    for r in samples:
        r["order"] = r["block"] // 2
    ab = pairs(samples, ["order", "case"], "arm", "metal", "ollama")
    assert len(ab) == 8 and all(a["prompt"] == b["prompt"] and a["tokens"] == b["tokens"] == 128
                                for a, b in ab)
    for group in zip(*ab):
        duration = sum(r["wallMS"] for r in group) / 1000
        print("HTTP", group[0]["arm"], "%.1f ms median first, %.3f s total, %.2f tok/s" %
              (median(r["firstMS"] for r in group), duration, 128 * len(group) / duration))
    print("HTTP native wall wins", sum(a["wallMS"] < b["wallMS"] for a, b in ab),
          "identical text", sum(a["answerSHA256"] == b["answerSHA256"] for a, b in ab))


def media():
    ab = pairs(rows("media"), ["name", "block"], "engine", "share", "ollama")
    assert len(ab) == 12 and all(a["input"] == b["input"] for a, b in ab)
    for key in ["peakMB", "p95MB"]:
        print(key, "smallest reduction %.2f%%, maxima %.1f / %.1f MB" %
              (min(100 * (1 - a[key] / b[key]) for a, b in ab), max(a[key] for a, b in ab),
               max(b[key] for a, b in ab)))
    for names in (["shapes1024", "screen-highlight", "earth-nasa"], ["mixed-amount", "spoken-jpeg"]):
        group = [(a, b) for a, b in ab if a["name"] in names]
        for key in ["ttft", "externalMS"]:
            print(names[0], key, "mean %.1f / %.1f ms, pooled %.3fx, minimum %.3fx" %
                  (mean(a[key] for a, b in group), mean(b[key] for a, b in group),
                   sum(b[key] for a, b in group) / sum(a[key] for a, b in group),
                   min(b[key] / a[key] for a, b in group)))
    print("OCR excluded, expected 7352", [(a["text"], b["text"]) for a, b in ab if a["name"] == "ocr768"])
    for engine in ("native", "ollama"):
        graded = defaultdict(list)
        for r in rows("quality"):
            if r["engine"] == engine:
                graded[r["name"]].append(r)
        for category, prefixes in [("invoices/charts", ("invoice-", "chart-")), ("ChartQA", "chartqa-"),
                                   ("mixed", "mixed-"), ("text", "text-"),
                                   ("speech", ("asr-negation", "asr-paused", "asr-quiet")),
                                   ("abstention", ("asr-noise", "asr-music", "asr-digital-silence"))]:
            group = [all(x["ok"] for x in cases) for name, cases in graded.items() if name.startswith(prefixes)]
            print(engine, category, sum(group), "/", len(group))
        print(engine, "ASR negation median completion %.1f ms" % median(r["completion"] for r in graded["asr-negation"]))


def parallel():
    for head, case in [("bf", "burst"), ("nv", "burst"), ("bf", "mixed")]:
        for arm in ("joined", "ollama"):
            group = [r for r in rows("batch") if (r["head"], r["case"], r["arm"]) == (head, case, arm)]
            print(case, head, arm, "pooled %.1f tok/s, peak %.1f MB" %
                  (harmonic_mean(r["rate"] for r in group), max(r["peakMB"] for r in group)))
    for arm in ("native", "ollama"):
        group = [r for r in rows("concurrent") if r["arm"] == arm and r["case"] == "reordered"]
        print("Four mixed", arm, "%.3f seconds" % mean(r["wall"] for r in group))
    for arm in ("metal", "ollama"):
        group = [r for r in rows("agent") if r["arm"] == arm]
        print("OpenCode", arm, sum(r["passed"] for r in group), "passed, %.3f s" % sum(r["seconds"] for r in group))


def partial_batch():
    records = list(csv.DictReader(extract("sweep/partial-batch.csv").splitlines()))
    for name, expected in (("burst", 8), ("mixed", 8), ("partial", 8), ("partialQ", 8),
                           ("width2", 20), ("width3", 20)):
        selected = [r for r in records if r["run"] in (name, name + "b")]
        ab = pairs(selected, ["run", "pair"], "candidate", "0", "1")
        assert len(ab) == expected and all(a["token_ids_sha256"] == b["token_ids_sha256"]
                                           and a["tokens"] == b["tokens"] for a, b in ab)
        for arm, group in zip(("control", "candidate"), zip(*ab)):
            tokens = sum(int(r["tokens"]) for r in group)
            rate = tokens / sum(float(r["elapsed_s"]) for r in group)
            finish = [float(t) for r in group for t in r["finish_s"].split()]
            mj = [float(r["device_gpu_mj"]) for r in group if r["device_gpu_mj"]]
            energy = "%.2f GPU mJ/token" % (sum(mj) / tokens) if len(mj) == len(group) else ""
            print(name, arm, "tok/s %.2f, p95 finish %.3f s" % (rate, percentile(finish)), energy)


def speech():
    data = rows("speech")
    for start, end in ((0, 8), (8, 10)):
        ab = pairs([r for r in data if start <= r["block"] < end], ["block", "idx"], "arm", "metal", "ollama")
        ok = [(a, b) for a, b in ab if not a["reason"] and not b["reason"]]
        print("Speech", len(ok), "complete pairs of", len(ab), "earlier first audio", sum(a["first"] < b["first"] for a, b in ok))
        for index in [0, 1]:
            group = [pair[index] for pair in ok]
            first = [1000 * r["first"] for r in group]
            print(group[0]["arm"], "median %.1f ms, p95 %.1f ms, worst %.1f ms, %.3fx real time" %
                  (median(first), percentile(first), max(first),
                   sum(r["duration"] for r in group) / sum(r["total"] for r in group)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?",
                        help="Rebuilt report directory (defaults to Git revision b942557)")
    HERE = parser.parse_args().directory
    text()
    http()
    media()
    parallel()
    partial_batch()
    speech()

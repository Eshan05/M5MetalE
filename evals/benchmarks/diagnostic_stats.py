"""Offline derivation from sanitized diagnostic observations, separate from CLI timings."""
from collections import defaultdict
from math import isclose, isfinite
from statistics import median

from bench_protocol import describe, paired, orders, TIERS
from results import live, require


def http_block(records, order):
    if [(r["arm"], r["case"]) for r in records] != [(a, c) for a in order for c in ("four", "late")]:
        raise ValueError("HTTP order or coverage")
    metrics, references = {}, {}
    for r in records:
        arm, case, rows = r["arm"], r["case"], r["rows"]
        key = f"http/{arm}/{case}/"
        ids = [(x["digest"], x["tokens"]) for x in rows]
        require(len(rows) == (4 if case == "four" else 2) and references.setdefault(case, ids) == ids,
                "HTTP reply drift")
        for i, row in enumerate(rows):
            require(0 < row["first_ms"] <= row["total_ms"] and 0 <= row["p95_ms"] <= row["max_ms"]
                    and row["tokens"] > 0, "HTTP client timing")
            for field in ("first_ms", "total_ms", "p95_ms", "max_ms"):
                metrics[f"{key}client{i}/{field}"] = row[field]
        metrics[key+"worstP95MS"] = max(x["p95_ms"] for x in rows)
        metrics[key+"maxGapMS"] = max(x["max_ms"] for x in rows)
        if case == "four":
            require(all(x["tokens"] == 96 for x in rows) and r["seconds"] > 0
                    and round(384/r["seconds"], 2) == r["burst_tok_s"], "HTTP burst denominator")
            rates = [96000/x["total_ms"] for x in rows]
            metrics[key+"fairness"] = sum(rates)**2/(4*sum(v*v for v in rates))
            metrics[key+"burstTPS"] = r["burst_tok_s"]
            metrics[key+"lastFirstMS"] = max(x["first_ms"] for x in rows)
        else:
            metrics[key+"incomingFirstMS"] = rows[1]["first_ms"]
    return metrics


def speech_row(row):
    marks, sizes, seconds = (row[k] for k in ("marks", "sizes", "seconds"))
    require(len(marks) == len(sizes) > 0 and sizes[0] == 1440 and 0 < marks[0] <= marks[-1] <= seconds
            and all(isfinite(x) for x in marks) and marks == sorted(marks)
            and all(type(x) is int and x > 0 for x in sizes), "Speech PCM timing")
    gap, ready = 0., 0.
    for mark, size in zip(marks, sizes):
        gap = max(gap, mark-marks[0]-ready)
        ready += size/24000
    return dict(firstMS=marks[0]*1000, seconds=seconds, realtime=ready/seconds, gapMS=gap*1000)


def higher(key):
    return key.endswith(("TPS", "/realtime", "/fairness", "/tok_s"))


def diagnostics(result, extra, mode):
    tier = TIERS[mode]
    series = defaultdict(list)
    if "http" in extra:
        for records, order in zip(extra["http"]["trials"], orders(["serial","continuous"], tier.concurrency,
                                                                  "queue"), strict=True):
            for k, v in http_block(records, order).items():
                series[k].append(v)
    for k, value in extra.get("diagnosticMetrics", {}).items():
        series["diagnostic/"+k].append(value)
    if mode == "release":
        require(live(extra["live"]).items() <= extra["diagnosticMetrics"].items(), "Live summary differs")
        for r in extra["live"]:
            prefix = "live/"+r["clip"]+"/"
            series[prefix+"firstDraftMS"].append(r["drafts"][0][0])
            if not r["delays_ms"] or not all(isfinite(d) for d in r["delays_ms"]):
                raise ValueError("Missing stable-word latency")
            series[prefix+"stableMS"].append(median(r["delays_ms"]))
            series[prefix+"finishMS"].append(r["finish_ms"])
        speech = extra["synthesis"]["trials"]
        require(speech.keys() == {f"{a}/{i}" for a in ("native","ollama") for i in range(1,13)}, "Speech arms")
        for k, rows in speech.items():
            require(len(rows) == tier.speech, "Speech trials")
            for r in rows:
                for field, v in speech_row(r).items():
                    series[f"speech/{k}/{field}"].append(v)
        require(len(extra["endurance"]) == tier.endurance, "Endurance sessions")
        for s in extra["endurance"]:
            rates = s["minutes"]
            require(len(rates) == 15 and all(isfinite(x) and x > 0 for x in rates)
                    and s["seconds"] > 0 and isclose(s["deliveredTPS"], s["tokens"]/s["seconds"])
                    and min(s["deliveredTPS"], s["p95GapMS"], s["gpuMJPerToken"]) > 0, "Endurance")
            for k in ("deliveredTPS", "p95GapMS", "gpuMJPerToken"):
                series["endurance/"+k].append(s[k])
            series["endurance/slowdown"].append(1-sum(rates[-5:])/sum(rates[:5]))
    result["diagnosticPairs"] = {}
    for label, values in series.items():
        result["metrics"][label] = describe(values)
        result["samples"][label] = values
        control = label.replace("http/continuous/", "http/serial/").replace("speech/native/", "speech/ollama/")
        if control != label and min(*values, *series[control]) > 0:
            result["diagnosticPairs"][label] = paired(dict(enumerate(series[control])),
                                                     dict(enumerate(values)), higher(label))

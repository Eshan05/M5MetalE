"""Validate the measurements before publishing any timing deltas."""
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, median, harmonic_mean

from context_curve import read_curve

AIR = Path(__file__).resolve().parents[1] / "m5-air"
RELEASE = AIR / "rerun-2026-12-14/summary.json"
CONTROL = ("text-control", "shapes1024", "mixed-amount", "asr-negation")
SETS = {"text": ("text-code", "text-explain", "review-2049"),
        "image": ("shapes1024", "screen-highlight"), "mixed": ("mixed-amount", "spoken-jpeg")}


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def require(value, label):
    if not value:
        raise ValueError(f"Invalid or incomplete measurement: {label}")


def release_metrics(s):
    """Keep the release scorer's original boundaries and fixed denominators."""
    metrics = {}
    for i, engine in enumerate(("metal", "ollama")):
        for kind in ("image", "mixed"):
            for field in ("externalMS", "ttft"):
                metrics[f"{engine}.{kind}.{field}"] = s["media"][kind][field]["means"][i]
        for field in ("peakMB", "p95MB"):
            metrics[f"{engine}.media.{field}"] = s["media"][field]["maxima"][i]
        for section in ("http", "speech", "agent"):
            for k, v in s[section][engine].items():
                metrics[f"{engine}.{section}.{k}"] = v
        for group in ("burst-bf", "burst-nv", "mixed-bf"):
            for field in ("tok_s", "peakMB"):
                metrics[f"{engine}.{group}.{field}"] = s["batch"][group][("joined","ollama")[i]][field]
        arm = ("native", "ollama")[i]
        metrics[f"{engine}.overlapping.wall_s"] = s["concurrent"][arm]["wall"]
        metrics[f"{engine}.asr.ms"] = s["quality"][arm]["negation"]["completionMS"]
        metrics[f"{engine}.quality.passed"] = s["quality"][arm]["passed"]
    for section in ("cli", "decode", "widths"):
        for name, fields in s[section].items():
            if isinstance(fields, dict):
                for key in ("tok_s", "p95ms", "peakMB"):
                    if key in fields:
                        metrics[f"metal.{section}.{name}.{key}"] = fields[key]
    soak = s["endurance"]
    for key in ("rate", "wallRate", "lastTen", "lastTenP95ms", "peakMB"):
        metrics["metal.32k.sustained." + key] = soak[key]
    for key in ("gpuMillijoulesPerToken", "gpuW"):
        metrics["metal.32k.sustained." + key] = soak["lastTenDevice"][key]
    metrics["metal.speech.earlier"] = s["speech"]["earlier"]
    metrics["metal.http.faster"] = s["http"]["faster"]
    for key in ("peakMB", "p95MB"):
        metrics[f"metal.media.{key}.minSavingPct"] = s["media"][key]["minSavingPct"]
    return metrics


def release_failures(s, ref):
    failures = []
    for section in ("decode", "concurrent"):
        if s[section]["sameIDs"] != ref[section]["sameIDs"]:
            failures.append(section + ".token-parity")
    for section in ("widths", "decode", "cli"):
        for key, baseline in ref[section].items():
            if isinstance(baseline, dict):
                field = "matches" if section == "cli" else "archivedMatches"
                if s[section][key][field] != baseline[field]:
                    failures.append(section + "." + key)
    for name, trial in ref["long"].items():
        actual = s["long"][name]
        if not actual["sameIDs"] or (trial["passed"] and not actual["passed"]):
            failures.append("long." + name)
    for arm in ("native", "ollama"):
        now = s["quality"][arm]
        require(now["passed"] + len(set(now["failed"])) == 26, "quality coverage")
        for key in set(now["failed"]) - set(ref["quality"][arm]["failed"]):
            failures.append(arm + "." + key)
    for arm in ("metal", "ollama"):
        if s["agent"][arm]["passed"] != 8:
            failures.append("agent." + arm)
    for key, row in ref["media"].items():
        if "correct" in row and any(a < b for a, b in zip(s["media"][key]["correct"], row["correct"], strict=True)):
            failures.append("media." + key)
    if s["speech"]["valid"] != 24 or s["speech"]["identicalWAVs"]["metal"] != 24:
        failures.append("speech.waveforms")
    e = s["endurance"]
    require(e["n"] > 0 and len(e["minutes"]) == 15, "endurance")
    if e["matchingReplies"] != e["n"]:
        failures.append("endurance.token-parity")
    return failures


def live(rows):
    require(Counter((r["clip"], r["trial"]) for r in rows) ==
            Counter((x, i) for x in ("fox396", "negation", "quiet", "gapped") for i in (1, 2)), "live speech")
    delays = [v for r in rows for v in r["delays_ms"]]
    require(all(r["correct"] and r["drafts"] for r in rows) and len(delays) == 108
            and None not in delays, "live transcript or word times")
    return {"live.firstDraftMS": median(r["drafts"][0][0] for r in rows),
            "live.stableMS": median(delays), "live.finishMS": median(r["finish_ms"] for r in rows)}


def stream_metrics(stream):
    metrics = {f"{engine}.publicStream32K.{key}": stream[engine][key]
               for engine in ("MetalEngine", "MLX-VLM")
               for key in ("first_median_s", "wall_mean_s", "pooled_decode_tps", "peak_MB")}
    for key in ("first_wins", "wall_wins", "mean_saved_s"):
        metrics[f"paired.publicStream32K.{key}"] = stream["paired"][key]
    return metrics


def context_metrics(path):
    return {f"{engine}.context.{length}.decodeTPS": rate
            for engine, series in read_curve(path).items() for length, rate in series.items()}


def published(*, historical=False):
    result = release_metrics(json.loads(RELEASE.read_bytes()))
    result.update(context_metrics(AIR / "context.csv"))
    if historical:
        result.update(kernel_metrics())
        result.update(prefill_metrics())
    # The public API and original generator have different timing boundaries.
    score = subprocess.check_output([sys.executable, "-B", AIR / "mlx-vlm-32k/score.py"])
    result.update(stream_metrics(json.loads(score)))
    with (AIR / "prefix-cow.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    require(len(pairs) == 8, "32K prefix trials")
    for path in ("resume", "shared"):
        for trial in ("0", "1"):
            off, on = sorted((r for r in pairs if r["path"] == path and r["round"] == trial),
                             key=lambda r: int(r["mib"]))
            require((off["mib"], on["mib"]) == ("0", "64") and off["cached"] == "0"
                    and int(on["cached"]) >= 32000 and off["prompt"] == on["prompt"]
                    and off["events_sha256"] == on["events_sha256"], "32K prefix parity")
        for budget in ("0", "64"):
            result[f"prefix.cow.{path}.{budget}.first_ms"] = mean(
                float(r["first_ms"]) for r in pairs if r["path"] == path and r["mib"] == budget)
    result.update(live([r for r in lines(AIR.parent / "multimodal/listen-latency.jsonl")
                        if r["binary"] == "lfm3-check"]))
    with (AIR / "mlx-vlm-text.csv").open() as f:
        text = list(csv.DictReader(f))
    for engine in ("MetalEngine", "MLX-VLM"):
        for suite, label, n in (("standard", "text", 12), ("extended", "long", 2)):
            r = [v for v in text if v["engine"] == engine and v["suite"] == suite]
            require(len(r) == n, suite)
            result[f"{engine}.{label}.decodeTPS"] = 127*n / sum(float(v["decode_s"]) for v in r)
            case = [v for v in r if int(v["input_tokens"]) >= 2049]
            result[f"{engine}.{label}.review_s"] = mean(float(v["wall_s"]) for v in case)
            if label == "long":
                result[f"{engine}.long.peakMB"] = max(float(v["worker_peak_MB"]) for v in case)
    for kind, tasks in SETS.items():
        with (AIR / "energy" / ("text.csv" if kind == "text" else "media.csv")).open() as f:
            table = list(csv.DictReader(f))
        for engine, code in (("MetalEngine","M"), ("Ollama","O"), ("MLX-VLM","V")):
            r = [v for v in table if v["engine"] == code and v["case"] in {t.replace("review-2049","review-standard") for t in tasks}]
            require(len(r) == (24 if kind == "text" else 12), "energy " + engine)
            result[f"{engine}.{kind}.mJ"] = sum(float(v["combined_mJ"]) for v in r) / (3072 if kind == "text" else 12)
    return result


def compare_requests(rows, expected, tasks, full):
    key = lambda r: (r["group"], r["block"], r["engine"], r["name"])
    require(Counter(map(key, rows)) == Counter(expected) and len(set(expected)) == len(rows), "engine matrix")
    groups = defaultdict(list)
    metrics, checks = {}, {}
    for r in rows:
        task = tasks[r["name"]]
        for f in ("input", "processPeakMB", "p95MB", "wall"):
            require(math.isfinite(r[f]) and r[f] > 0, f)
        require(all(math.isfinite(r[k]) and r[k] >= 0 for k in ("gpuMJ", "cpuMJ", "dramMJ")), "energy")
        require(r["gpuMJ"] + r["cpuMJ"] + r["dramMJ"] > 0, "counters")
        require(isinstance(r["count"], int) and 0 <= r["count"] <= task["limit"], "token count")
        if "expect" in task:
            require(isinstance(r["correct"], bool), "ungraded answer")
        if task.get("score") != "abstain" or r["text"].strip():
            require(r["text"].strip() and 0 < r["count"] <= task["limit"] and r["firstTextMS"] > 0, key(r))
        if "length" in task:
            require(r["input"] == task["length"] and r["count"] == 128 and r["decodeTPS"] > 0, key(r))
        name = r["engine"] + "." + r["name"]
        if r["correct"] is not None:
            checks[name] = checks.get(name, True) and r["correct"]
        groups[name].append(r)
    for name, samples in groups.items():
        for field in ("wall", "firstTextMS", "p95MB", "processPeakMB", "decodeTPS"):
            values = [r.get(field) for r in samples if r.get(field) is not None]
            if values:
                metrics[f"{name}.{field}"] = (max if field.endswith("MB") else median)(values)
    if full:
        for engine in ("MetalEngine", "Ollama", "MLX-VLM"):
            for kind, names in SETS.items():
                sample = [r for r in rows if r["engine"] == engine and r["name"] in names]
                require(len(sample) == (24 if kind == "text" else 12), "energy blocks")
                metrics[f"{engine}.{kind}.mJ"] = sum(r["gpuMJ"]+r["cpuMJ"]+r["dramMJ"] for r in sample) / (3072 if kind == "text" else 12)
            for kind, names in (("text", SETS["text"]), ("long", ["review-32585"])):
                sample = [r for r in rows if r["engine"] == engine and r["name"] in names]
                metrics[f"{engine}.{kind}.decodeTPS"] = harmonic_mean(r["decodeTPS"] for r in sample)
                metrics[f"{engine}.{kind}.review_s"] = mean(r["wall"] for r in sample if r["input"] >= 2049)
                if kind == "long":
                    metrics[f"{engine}.long.peakMB"] = max(r["processPeakMB"] for r in sample)
    return metrics, checks


def prefill_metrics(out=None):
    result = {}
    for variant, archive in (("ungrouped", "attention/long-prefill"), ("unbanded", "attention/banded-prefill"),
                             ("unfused", "ffn/swiglu-prefill")):
        path = (out / "experiments/prefill" / ("pair-" + variant) / "paired.csv"
                if out else AIR / (archive + ".csv"))
        with path.open() as f:
            rows = list(csv.DictReader(f))
        expected = {(str(i), arm, name) for i in (1,2) for arm in ("ref","after")
                    for name in ("code-review","incident-handoff","fiction-analysis")}
        require(len(rows) == 12 and {(r["round"],r["arm"],r["name"]) for r in rows} == expected, variant)
        for arm in ("ref", "after"):
            for field in ("prefill_s","first_id_s","decode_tps","peak_mb"):
                result[f"prefill.{variant}.{arm}.{field}"] = median(float(r[field]) for r in rows if r["arm"] == arm)
    return result


def additional_metrics(out):
    result = prefill_metrics(out)
    for test, rounds in (("short",4),("bf16",2),("cow",2),("miss",1),("hit",1)):
        with (out / f"prefix-{test}.csv").open() as stream:
            samples = list(csv.DictReader(stream))
        require(len(samples) == 4*rounds, "prefix-" + test)
        for row in samples:
            key = (row["path"],row["mib"])
            subset = [r for r in samples if (r["path"],r["mib"]) == key]
            require(sorted(int(r["round"]) for r in subset) == list(range(rounds)), key)
            for field in ("first_ms","worker_peak_mb"):
                result[f"prefix.{test}.{key[0]}.{key[1]}.{field}"] = median(float(r[field]) for r in subset)
    result.update(stream_metrics(json.loads((out / "stream.json").read_bytes())))
    return result


def extras(out, metrics, checks):
    from compare import collect
    rows = lines(out / "mlx.jsonl")
    fixtures = {r["name"]:r for r in collect.run.fixtures()}
    for engine, group in (("MLX-VLM", [v for v in rows if v["name"] == "context"]),
                          ("Ollama", lines(out / "ollama-context.jsonl"))):
        require(len(group) == len(fixtures) == 7, engine + " context")
        seen = set()
        for r in group:
            key = r.get("case", r["name"])
            seen.add(key)
            reply = r["text"][0] if engine == "MLX-VLM" else r["text"]
            checks[engine + ".long." + key] = collect.run.passes(fixtures[key], reply)
        require(seen == fixtures.keys(), "context coverage")
    rows = [r for r in rows if r["name"] != "context"]
    require(Counter(v["name"] for v in rows) == {"burst":2,"mixed":2,"width2":2,"width3":2,"speech":24}, "MLX trials")
    for name in ("burst","mixed","width2","width3"):
        group = [v for v in rows if v["name"] == name]
        metrics[f"MLX-VLM.{name}.wallTPS"] = sum(v["count"] for v in group)/sum(v["wall"] for v in group)
    audio = [v for v in rows if v["name"] == "speech"]
    require(Counter(v["index"] for v in audio) == {i:2 for i in range(1,13)}, "MLX speech")
    metrics["MLX-VLM.speech.realTime"] = sum(v["duration"] for v in audio)/sum(v["total"] for v in audio)
    for r in audio:
        key = "MLX-VLM.speech.stop." + str(r["index"])
        checks[key] = checks.get(key, True) and r["reason"] == "stop"
    metrics.update(live(lines(out / "listen.jsonl")))
    names = lines(out / "names.jsonl")
    require(len({(r["voice"], r["name"]) for r in names}) == len(names) == 18, "name trials")
    checks["live.names"] = all(r["hit"] and r["exact"] for r in names)
    for name, count in (("documents",8), ("linked-documents",12), ("controls",40)):
        doc = json.loads((out / name / "score.json").read_bytes())
        require(doc["total"] == count and doc["passed"] + len(doc["failed_one_based"]) == count, name)
        for i in range(1, count + 1):
            checks[f"{name}.{i}"] = i not in doc["failed_one_based"]


def delta(now, reference):
    if reference is None or not reference:
        return "—"
    return f"{reference:,.3f} ({100*(now/reference-1):+.1f}%)"


def regressions(current, previous):
    require(previous["schema"] == current["schema"] and previous["status"] == "passed", "previous snapshot")
    if current["run"].get("publicWorkload") != previous["run"].get("publicWorkload"):
        raise ValueError("Incompatible public panel")
    for field in ("mode", "chip", "model", "mlxModel", "workload"):
        require(current["run"][field] == previous["run"][field], "incompatible " + field)
    if "metrics" in current:
        # First-token and decode rates can be undefined for legitimate abstentions or one-token replies.
        missing = {k for k in previous["metrics"].keys() - current["metrics"].keys()
                   if not k.endswith((".firstTextMS", ".decodeTPS", ".tok_s"))}
        require(not missing, f"prior metrics missing {sorted(missing)}")
    return [key for key, passed in previous["checks"].items() if passed and not current["checks"].get(key)]


def http_admission(records, metrics):
    expected = [(i, arm, t) for i, arm in enumerate(("whole","adaptive","adaptive","whole")) for t in (-1,0,1)]
    require([(r["block"],r["arm"],r["trial"]) for r in records] == expected, "HTTP admission coverage")
    require(all(len(r["rows"]) == 2 for r in records) and len({
        tuple((v["tokens"],v["digest"]) for v in r["rows"]) for r in records
    }) == 1, "HTTP admission parity")
    for arm in ("whole","adaptive"):
        rows = [r["rows"] for r in records if r["arm"] == arm and r["trial"] >= 0]
        for i, key, label in ((0,"max_ms","maxGap"),(0,"p95_ms","p95Gap"),(1,"first_ms","incomingFirst"),
                              (0,"total_ms","activeTotal")):
            metrics[f"http.admission.{arm}.{label}MS"] = median(pair[i][key] for pair in rows)


def http_queue(records, metrics, checks):
    trials = {(r.get("arm"), r["case"]): r for r in records}
    cases = {(a, c) for a in ("serial", "continuous") for c in ("four", "late")}
    require(len(records) == 6 and trials.keys() == cases | {(None,"native"), (None,"two_still_alternate_wording")},
            "HTTP scheduler coverage")
    for case, n in [("four", 4), ("late", 2)]:
        control = trials["serial", case]["rows"]
        for arm in ("serial", "continuous"):
            trial = trials[arm, case]
            rows = trial["rows"]
            require(len(rows) == n and all(a["digest"] == b["digest"] and a["tokens"] == b["tokens"] > 0
                                          for a, b in zip(rows, control, strict=True)), "HTTP output parity")
            key = "http." + arm + "." + case
            if case == "four":
                require(trial["burst_tok_s"] > 0, "HTTP throughput")
                metrics[key + ".burstTPS"] = trial["burst_tok_s"]
                metrics[key + ".lastFirstMS"] = max(r["first_ms"] for r in rows)
            else:
                metrics[key + ".incomingFirstMS"] = rows[1]["first_ms"]
            metrics[key + ".maxGapMS"] = max(r["max_ms"] for r in rows)
            metrics[key + ".worstP95MS"] = max(r["p95_ms"] for r in rows)
    native = trials[None, "native"]
    require(native["cancelled"] >= 2 and not any(native[k] for k in ("decoding","queued","preparing","prefilling")),
            "HTTP queue drain")
    checks["http.sampled.endColor"] = trials[None, "two_still_alternate_wording"]["actual"].strip().lower() == "blue"


def single_pass_reference():
    """Same units as compare_requests. Keep repeated benchmarks in a separate column."""
    from observations import load
    result = {}
    for engine, cases in load().items():
        for name, row in cases.items():
            prefix = "public." if name.startswith(("IFEval-", "RULER-", "OCRBench-", "OmniBench-")) else ""
            for field in ("wall", "firstTextMS", "p95MB", "processPeakMB", "decodeTPS"):
                if row[field] != "":
                    result[f"{prefix}{engine}.{name}.{field}"] = row[field]
            if name.startswith("review-"):
                result[f"{engine}.context.{row['input']}.decodeTPS"] = row["decodeTPS"]
    return result


def report(out, info, groups, previous):
    from compare import schedule
    full = info["mode"] == "full"
    expected = [(g, i, e, t["name"]) for g, i, e, tasks in schedule(groups, full) for t in tasks]
    rows = lines(out / "requests.jsonl")
    tasks = {t["name"]: t for group in groups.values() for t in group}
    metrics, checks = compare_requests(rows, expected, tasks, full)
    http_queue(lines(out / "http-queue.jsonl"), metrics, checks)
    video = json.loads((out / "video-accuracy.json").read_bytes())
    require(set(video) == {"spoken", "spokenMuted", "typed"} and
            all(isinstance(v, bool) for v in video.values()), "end-color controls")
    checks.update({f"video.endColor.{k}": v for k, v in video.items()})
    failures = []
    if full:
        panel = json.loads((out / "public/once.json").read_bytes())
        require(panel["run"]["worker"] == info["artifacts"]["release"]["lfm3-check"] and
                panel["run"]["workload"] == info["publicWorkload"] and
                panel["requests"] == len(panel["checks"]) == 144, "external comparisons")
        checks.update({"public." + k: v for k, v in panel["checks"].items()})
        metrics.update({"public." + k: v for k, v in panel["metrics"].items()})
        release = json.loads((out / "release.json").read_bytes())
        failures.extend(release_failures(release, json.loads(RELEASE.read_bytes())))
        metrics.update(release_metrics(release))
        for arm, group in release["quality"].items():
            for name in json.loads((AIR / "repro/cases/quality.json").read_bytes()):
                checks[f"release.{arm}." + name["name"]] = name["name"] not in group["failed"]
        for name, trial in release["media"].items():
            if "correct" in trial:
                for engine, count in zip(("metal","ollama"), trial["correct"], strict=True):
                    checks[f"release.{engine}.media.{name}"] = count == 2
        for name, trial in release["long"].items():
            checks["release.long." + name] = trial["passed"]
            if trial["tok_s"] is not None:
                metrics["metal.long." + name + ".tok_s"] = trial["tok_s"]
        http_admission(lines(out / "http-admission.jsonl"), metrics)
        extras(out, metrics, checks)
        metrics.update(context_metrics(out / "context/context.csv"))
        metrics.update(kernel_metrics(out))
        metrics.update(additional_metrics(out))
        for r in lines(AIR.parent / "long-context/results/scored.jsonl"):
            if r["engine"] == "ollama" and r["passFacts"] and not checks["Ollama.long." + r["case"]]:
                failures.append("Ollama.long." + r["case"])
    for key, value in checks.items():
        if key.split(".")[-1] in CONTROL or key == "live.names" or (
                key.startswith(("documents.", "linked-documents.", "controls."))):
            if not value:
                failures.append(key)
    require(all(math.isfinite(v) for v in metrics.values()), "finite metrics")
    current = dict(schema=1, run=info, requests=len(rows) + (144 if full else 0), metrics=metrics, checks=checks)
    old = json.loads(previous.read_bytes()) if previous else None
    if full:
        require(published(historical=True).keys() <= metrics.keys(), "published metrics missing")
    if old:
        current["conditionsChanged"] = [k for k in ("powerSource", "lowPowerMode")
                                        if old["run"].get(k) != info.get(k)]
        failures.extend(regressions(current, old))
        current["prior"] = old["run"]["source"]
        current["priorCommit"] = old["run"]["commit"]
        current["versionChanges"] = [k for k in ("swift", "python", "mlx", "ollama", "macOS")
                                     if old["run"].get(k) != info.get(k)]
    current.update(status="failed" if failures else "passed", regressions=sorted(set(failures)))
    (out / "snapshot.json").write_text(json.dumps(current, indent=2, sort_keys=True, allow_nan=False) + "\n")
    reference = published(historical=info["mode"] == "full")
    observed = single_pass_reference()
    header = [f"## M5 {info['mode']} · {current['status']}", "",
              f"Revision `{info['commit'][:12]}` · source `{info['source'][:12]}` · {info['started']}",
              f"Release worker SHA-256 `{info['artifacts']['release']['lfm3-check']}`",
              f"{current['requests']} measured comparison requests. {sum(checks.values())}/{len(checks)} answer checks passed.",
              f"macOS {info['macOS']} · MLX / MLX-VLM {info['mlx']} · {info['ollama']}",
              "Changed versions · " + (", ".join(current["versionChanges"]) or "none") if old else "",
              f"{info.get('powerSource', 'Power source unrecorded')} · Low Power Mode {info.get('lowPowerMode', 'unrecorded')}",
              "Local edits included." if info["dirty"] else "Clean checkout.",
              "Power settings differ from the previous run." if current.get("conditionsChanged") else "",
              "Timing deltas are advisory. The single-pass column uses one observation per case.",
              "Positive changes mean a larger number. Latency, memory and energy favor smaller numbers.",
              ("Compared with the published measurements." if full else "Smoke only. No full performance claims refreshed.") if not old else
              f"Prior snapshot from {old['run']['started']} at `{old['run']['commit'][:12]}`.",
              "", "### Correctness regressions", ", ".join(current["regressions"]) or "None detected.",
              "", "### Unmet checks", ", ".join(sorted(k for k,v in checks.items() if not v)) or "None.",
              "", "### Measurements", "", "| Metric | This run | Prior (change) | Repeated (change) | Single pass (change) |",
              "|---|---:|---:|---:|---:|"]
    table = [f"| {k} | {v:,.3f} | {delta(v, old['metrics'].get(k) if old else None)} | {delta(v, reference.get(k))} | {delta(v, observed.get(k))} |"
             for k, v in sorted(metrics.items(), key=lambda item: (item[0] not in reference, item[0]))]
    (out / "summary.md").write_text("\n".join(header+table)+"\n")
    print(header[0])
    if failures:
        raise ValueError("Correctness regression. See summary.md")


def kernel_metrics(root=None):
    """Compare medians within an arm and shape. Discard declared warmups."""
    series = defaultdict(list)
    for directory, file, dims, values in (
        ("experiments", "admission", "chunk", "stall_ms new_first_ms"),
        ("experiments", "batch", "width threads down_rows", "gpu_ms"),
        ("experiments", "direct", "queries context arm", "gpu_ms"),
        ("experiments", "reuse", "file candidate", "first_ms"),
        ("experiments", "overlap", "file candidate", "first_ms"),
        ("experiments", "long", "file candidate", "first_ms"),
        ("experiments", "spec", "name mode", "elapsed_s p95_gap_ms"),
        ("experiments", "chain", "name mode", "elapsed_s p95_gap_ms"),
        ("second-pass/blocked", "first", "positions variant", "us"),
        ("second-pass/blocked", "second", "positions variant", "us"),
        ("second-pass", "lanes-a", "positions variant", "us"),
        ("second-pass", "lanes-b", "positions variant", "us"),
        ("second-pass", "gather", "mode", "gpu_ms"),
        ("second-pass/head", "head", "arm", "gpu_us"),
        ("second-pass/tail", "tail", "tokens arm", "wall_ms gpu_ms"),
        ("second-pass/submit", "submit", "tokens arm", "encode_us submit_us gpu_us gap_us wall_us p95_ms"),
        ("second-pass/resident", "resident", "tokens arm", "encode_us submit_us gpu_us gap_us wall_us p95_ms"),
        ("second-pass/resident", "boundaries", "tokens test accepted arm", "return_ms"),
        ("second-pass/features", "features", "case arm", "prepare_ms first_ms done_ms wall_ms p95_mb peak_mb"),
        ("second-pass/audio", "times", "input chunk", "stream_ms"),
        ("tile-search", "final", "tokens", "after_gpu_ms"),
    ):
        if root:
            prefix = {"experiments":"m5-six", "second-pass":"metal-yellow", "second-pass/blocked":"metal-blocks",
                      "second-pass/head":"metale-head", "second-pass/tail":"metale-tail",
                      "second-pass/submit":"metale-submit", "second-pass/resident":"metale-resident",
                      "second-pass/features":"metale-feature",
                      "second-pass/audio":"metal-green-replay", "tile-search":"m5-tile-search"}[directory]
            if file == "gather":
                prefix = "metal-green-replay"
            name, = (root / "experiments").glob(f"{prefix}.*/**/{file}.csv")
        else:
            name = AIR / directory / (file + ".csv")
        with name.open() as stream:
            entries = list(csv.DictReader(stream))
        require(entries, file)
        for r in entries:
            if file != "boundaries" and int(r["round"]) < (1 if file in ("reuse", "overlap", "long") else 0):
                continue
            shape = ".".join(r[d] for d in dims.split())
            for value in values.split():
                series[f"probe.{directory}.{file}.{shape}.{value}"].append(float(r[value]))
    if root:
        soak, = (root / "experiments").glob("metale-resident.*/soak.csv.gz")
    else:
        soak = AIR / "second-pass/resident/soak.csv.gz"
    metrics = {k:median(v) for k,v in series.items()}
    with gzip.open(soak, "rt") as stream:
        timed = [r for r in csv.DictReader(stream) if int(r["pair"]) >= 0]
    # Keep the end of the run visible when a warm speedup disappears under load.
    def p95(values):
        return sorted(values)[math.ceil(.95*len(values))-1]

    for arm in ("0", "2"):
        for period, start in (("all", 0), ("final5m", 600)):
            rows = [r for r in timed if r["arm"] == arm and float(r["start"]) >= start]
            key = f"probe.second-pass/resident.soak.{arm}.{period}"
            require(rows, key)
            tokens = len(rows)*128
            metrics[key+".tok_s"] = tokens/sum(float(r["wall"]) for r in rows)
            metrics[key+".p95_gap_ms"] = p95([int(v) for r in rows for v in r["gaps"].split()])/1000
            metrics[key+".p95_mb"] = p95([float(r["mb"]) for r in rows])
            metrics[key+".gpu_mj_per_token"] = sum(float(r["gpu"]) for r in rows)/tokens
            metrics[key+".component_mj_per_token"] = sum(
                float(r[k]) for r in rows for k in ("gpu", "dram", "ecpu", "pcpu"))/tokens
    return metrics

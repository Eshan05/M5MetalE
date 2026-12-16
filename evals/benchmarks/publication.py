"""Render public evidence from sanitized observations. This module never launches a model."""
from hashlib import sha256
from html import escape
import json
import math
from diagnostic_stats import diagnostics, higher
from bench_protocol import PRIMARY, SEED, orders, independent, describe, estimates
from pathlib import Path
import sys

from artifacts import FIRST_ARCHIVE, FIRST_REVISION, FIRST_RUNTIME, digest, harness_digest, runtime_digest
from bench_protocol import ARMS, METAL, VERSION, TIERS, analyze, fingerprint, schedule, coverage, FIXED
from candidate import inspect_package
from results import CONTROL, public_breakdown


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def compatible(plan, run, prior):
    if (prior["schema"] != VERSION or prior["status"] != "passed"
            or prior["tier"] != plan["tier"] or prior["workload"] != plan["workload"]):
        raise ValueError("Prior snapshot belongs to an incompatible series")
    if plan["tier"] == "release" and (not prior["run"]["candidate"] or prior["run"]["dirty"]
            or prior["run"]["packageSHA256"] == run["packageSHA256"]):
        raise ValueError("A distinct clean release archive is required")
    for field in ("chip", "hardware", "ramBytes", "model", "mlxModel"):
        if run[field] != prior["run"][field]:
            raise ValueError("Baseline changed: " + field)


def summarize(plan, run, rows, extra, checks, prior=None):
    if "calibration" in extra:
        controls = extra["calibration"]["memorySampler"]
        if controls:
            if [t["sampling"] for t in controls] != [True, False, False, True] or any(
                    t["count"] != 128 or not math.isfinite(t["wallMS"]) or t["wallMS"] <= 0 for t in controls):
                raise ValueError("Invalid sampler calibration")
    result = analyze(plan, rows)
    diagnostics(result, extra, plan["tier"])
    if plan["tier"] != "smoke":
        from video_panel import include
        include(result, extra["nativeVideo"], plan["tier"])
    checks = dict(checks)
    if plan["tier"] == "release":
        names = sorted(plan["holdout"])
        if len(names) != 25:
            raise ValueError("Holdout coverage")
        jobs = [dict(name=name, block=0, order=order) for name, order in
                zip(names, orders(PRIMARY, len(names), SEED), strict=True)]
        held = analyze(dict(tier="release", jobs=jobs), extra["holdout"])
        for k in ("samples", "metrics", "checks"):
            result[k].update({"held/"+name:value for name,value in held[k].items()})
        for r in extra["holdout"]:
            checks[f"held.{r['engine']}.{r['name']}"] = r["correct"]
    if "replay" in extra:
        replay = extra["replay"]
        if set(replay["cross"]) != {"MLX-VLM","MLX-Q8"} or replay["steps"] <= 0:
            raise ValueError("Missing replay controls")
        result["logits"] = {}
        for engine, comp in replay["cross"].items():
            errors, ms = comp["errors"], comp["forwardMS"]
            if (len(errors) != replay["steps"] or len(ms) != len(errors) or comp["steps"] != len(errors)
                    or any(not math.isfinite(v) or v < 0 for row in errors for v in row)
                    or not all(math.isfinite(v) and v > 0 for v in ms)
                    or not set(comp["disagreements"]) <= set(range(len(errors)))):
                raise ValueError("Invalid logit comparison")
            result["logits"][engine] = dict(maxAbs=max(v[0] for v in errors),
                rmse=math.sqrt(sum(v[1] for v in errors)/len(errors)), disagreements=len(comp["disagreements"]))
    failures = [key for key, r in result["checks"].items()
                if key.split("/")[0] in CONTROL and r["passed"] < r["total"]]
    if plan["tier"] == "release":
        for k, passed in checks.items():
            if not passed and (k.split(".")[-1] in CONTROL or k == "live.names"
                               or k.startswith(("documents.", "linked-documents.", "controls."))):
                failures.append(k)
    changes, versions = {}, []
    if prior:
        compatible(plan, run, prior)
        versions = [key for key in ("macOS", "swift", "python", "mlx", "ollama", "ollamaBinary",
                                    "llamaBinary", "gguf", "projector", "harness")
                    if run.get(key) != prior["run"].get(key)]
        for key, old in prior["checks"].items():
            new = result["checks"].get(key)
            if (new is None or new["total"] != old["total"] or new["passed"] < old["passed"]
                    or new.get("wordEdits", 0) > old.get("wordEdits", 0)):
                failures.append(key)
        for key, passed in prior["controls"].items():
            if key not in checks or (passed and not checks[key]):
                failures.append(key)
        old_video = prior.get("extra", {}).get("nativeVideo")
        if old_video and old_video["cases"] != extra["nativeVideo"]["cases"]:
            raise ValueError("Native video case definitions changed")
        jobs = {}
        for key, old in prior["metrics"].items():
            before = prior["samples"][key]
            if describe(before) != old:
                raise ValueError("Inconsistent baseline samples for "+key)
            now = result["samples"].get(key)
            if not now or (len(now) != len(before) and not key.endswith("/successfulWallMS")):
                failures.append(key)
                continue
            # AVFoundation can change MP4 metadata on each export. Keep the
            # correctness gates, but never compare timings for different bytes.
            if key.startswith("av-") and old_video:
                from video_panel import same_inputs
                if not same_inputs(key.split("/")[0], old_video, extra["nativeVideo"]):
                    continue
            jobs[key] = (before, now, higher(key))
        changes = estimates(independent, jobs)
        for key, (before, now, _) in jobs.items():
            if key.endswith("/successfulWallMS") and len(now) != len(before):
                changes[key].update(verdict="inconclusive", interval=None)
        if "replay" in extra and any(extra["replay"][k] != prior["extra"]["replay"][k]
                                    for k in ("predicted","tape","promptIDs")):
            failures.append("forced-token predictions")
    return dict(schema=VERSION, tier=plan["tier"], workload=plan["workload"], run=run,
                status="failed" if failures else "passed", failures=sorted(set(failures)),
                prior=(prior["run"].get("historicalRuntime") or prior["run"]["commit"]) if prior else None,
                priorSnapshot=fingerprint(prior) if prior else None, changes=changes, versionsChanged=versions,
                controls=checks, extra=extra, **result)


def summary(snapshot):
    run = snapshot["run"]
    result = [f"## M5 {snapshot['tier']} · {snapshot['status']}",
              f"Source `{run['commit']}` · protocol {VERSION} · worker `{run['worker']}`",
              f"Runtime revision · {run.get('historicalRuntime') or run['commit']}",
              f"Archive SHA-256 `{run['packageSHA256']}`",
              f"Baseline · {snapshot['prior'] or 'none, establishing a baseline'}",
              ("Advisory timing changes vs prior · " + " · ".join(
                  f"{k} {sum(v['verdict']==k for v in snapshot['changes'].values())}"
                  for k in ("improvement","equivalent","inconclusive","regression"))
               if snapshot["prior"] else "No prior-run regression conclusion is available."),
              "Changed tools or adapters · " + (", ".join(snapshot["versionsChanged"]) or "none recorded"),
              *[f"- {name} · {profile}" for name, profile in sorted(snapshot["profiles"].items())], "",
              "Warm, fresh workers. One prompt per process after an unrelated warmup. "
              "Timings include client processing. Energy is device-wide. Worker footprint, RSS and "
              "sampled server footprint are separate measures.",
              "Each ratio uses MetalEngine and its competitor in the same randomized block. "
              "Above 1 favors MetalEngine. Intervals are per-case paired bootstrap estimates. "
              "Performance changes are advisory.", "",
              "### Answer checks", "All measured attempts count, including existing failures."]
    for key, r in sorted(snapshot["checks"].items()):
        wer = f" · WER {r['wordEdits']/r['refWords']:.2%}" if "wordEdits" in r else ""
        result.append(f"- {key} · {r['passed']}/{r['total']}{wer}")
    public = {k.removeprefix("public."):v for k,v in snapshot["controls"].items() if k.startswith("public.")}
    if public:
        result += public_breakdown(public, sorted(k.split(".", 1)[1] for k in public if k.startswith("MetalEngine.")))
    result += ["", "### Missed diagnostic checks"]
    for key, ok in sorted(snapshot["controls"].items()):
        if not ok:
            result.append("- " + key)
    if snapshot["failures"]:
        result += ["### Correctness or coverage regressions", *["- " + k for k in snapshot["failures"]]]
    extra = snapshot["extra"]
    if "nativeVideo" in extra:
        from video_panel import report
        result += report(snapshot)
    if "replay" in extra:
        replay = extra["replay"]
        result += ["", f"Forced replay · {len(replay['disagreements'])} disagreements in {replay['steps']} steps."]
        for engine, err in sorted(snapshot["logits"].items()):
            result.append(f"- {engine} vs MetalEngine · full vocabulary RMSE {err['rmse']:.5f}, "
                          f"max absolute error {err['maxAbs']:.5f}, {err['disagreements']} argmax differences")
    held = {k.removeprefix("held."):v for k,v in snapshot["controls"].items() if k.startswith("held.")}
    if held:
        section = public_breakdown(held, sorted(k.split(".",1)[1] for k in held if k.startswith("MetalEngine.")))
        result += [s.replace("Public development subsets", "Reserved evaluation subsets") for s in section]
    calibration = extra.get("calibration", {}).get("memorySampler")
    if calibration:
        on, off = (sum(t["wallMS"] for t in calibration if t["sampling"] == flag) for flag in (True, False))
        result.append(f"Sampler on vs off · {on/off-1:+.1%} elapsed time in two observations per setting. "
                      "No correction applied.")
    if "http" in extra:
        result += ["", "### Packaged HTTP bursts", ""]
        result.extend(f"- {k} · median {v['median']:.3f} over {v['n']} bursts"
                      for k,v in sorted(snapshot["metrics"].items()) if k.startswith("http/"))
    if "endurance" in extra:
        result += ["", "### Diagnostic clients", "",
                   "Separate library builds measure cached endurance and speech generation. "
                   "The speech trials in snapshot.json use twelve prompts per arm."]
        for i, s in enumerate(extra["endurance"], 1):
            slowdown = snapshot["samples"]["endurance/slowdown"][i-1]
            result.append(f"- Session {i} · {s['deliveredTPS']:.2f} tok/s · {s['p95GapMS']:.2f} ms p95 gap · "
                          f"{slowdown:.1%} slowdown · {s['gpuMJPerToken']:.2f} GPU mJ/token")
    for title, group in [("Default and alternative configurations vs MetalEngine","pairs"),
                         ("Precision controls · treatment vs control","precision"),
                         ("Continuous vs serial HTTP and native vs Ollama speech","diagnosticPairs"),
                         ("Candidate vs previous build · independent samples","changes")]:
        if not snapshot[group]:
            continue
        result += ["", "### " + title, "", "Positive deltas mean larger values. Ratios above one favor the candidate.",
                   "", "| Case / metric | n | Delta | Ratio | 95% interval | Result |",
                   "|---|---:|---:|---:|---:|---|"]
        for key, pair in sorted(snapshot[group].items()):
            ci = "—" if pair["interval"] is None else "{:.3f}–{:.3f}".format(*pair["interval"])
            ratio = "—" if pair["ratio"] is None else f"{pair['ratio']:.3f}×"
            n = f"{pair['previousN']} → {pair['n']}" if "previousN" in pair else pair["n"]
            result.append(f"| {key} | {n} | {pair['difference']:+.3f} | {ratio} | {ci} | {pair['verdict']} |")
    result += ["", "### Measurements", "", "Successful latency counts only correct answers. "
               "p95 requires 40 trials. Diagnostic aggregates count as a single observation.", "",
               "| Case / engine / metric | n | Median | p95 |", "|---|---:|---:|---:|"]
    for key, r in sorted(snapshot["metrics"].items()):
        tail = "—" if r["p95"] is None else f"{r['p95']:.2f}"
        result.append(f"| {key} | {r['n']} | {r['median']:.3f} | {tail} |")
    return "\n".join(result)+"\n"


def highlights(snapshot):
    rows = ["### Apple M5 · 32K code prompt", "",
            "Median time for 128 output tokens after 32,585 input tokens. "
            "This fixed-length task measures speed. Review quality is ungraded.", "",
            "| Configuration | Trials | First text | 128 tokens | Peak worker footprint¹ |",
            "|---|---:|---:|---:|---:|"]
    for engine in ARMS:
        prefix = "review-32585/" + engine + "/"
        wall, first, peak = (snapshot["metrics"][prefix+k] for k in ("wallMS", "firstMS", "footprintMB"))
        if first["n"] != wall["n"]:
            raise ValueError("Incomplete streaming measurements")
        rows.append(f"| {engine} | {wall['n']} | {first['median']/1000:.2f} s | "
                    f"{wall['median']/1000:.2f} s | {peak['maximum']/1000:.2f} GB |")
    return "\n".join(rows + ["", "¹ Maximum lifetime footprint across fresh workers, including warmup. "
                             "See the attached benchmark report for conditions, answer checks and intervals.", ""])


def chart(snapshot):
    bars = []
    for engine in ARMS:
        stat = snapshot["metrics"]["review-32585/"+engine+"/wallMS"]
        bars.append((engine, stat["median"]/1000))
    largest = max(v for _, v in bars)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="420" viewBox="0 0 780 420">',
           '<rect width="780" height="280" fill="#fff"/>',
           '<g font-family="system-ui,sans-serif" font-size="16" fill="#202938">',
           '<text x="16" y="28" font-weight="bold">32K input · 128 output tokens · median seconds on Apple M5 · lower is faster</text>']
    for i, (name, value) in enumerate(bars):
        y = 52 + i * 44
        width = 490 * value / largest
        color = "#127965" if name == METAL else "#62738a"
        svg += [f'<text x="16" y="{y+18}">{escape(name)}</text>',
                f'<rect x="160" y="{y}" width="{width:.2f}" height="24" fill="{color}"/>',
                f'<text x="{172+width:.2f}" y="{y+18}">{value:.2f} s</text>']
    return "\n".join(svg + ["</g></svg>"])+"\n"


def finish(out, plan, run, rows, extra, checks, prior):
    snapshot = summarize(plan, run, rows, extra, checks, prior)
    snapshot["profiles"] = {e: ARMS[e] for e in sorted({r["engine"] for r in rows})}
    write(out/"trials.json", rows)
    write(out/"diagnostic-trials.json", dict(extra=extra, controls=checks))
    (out/"summary.md").write_text(summary(snapshot))
    if snapshot["failures"]:
        write(out/"snapshot.json", snapshot)
        raise ValueError("Correctness or coverage regression. See summary.md")
    if plan["tier"] == "release":
        (out/"measurements.md").write_text(highlights(snapshot))
        (out/"comparison.svg").write_text(chart(snapshot))
        verify(out, out/"diagnostics/MetalEngine-macos-arm64.tar.gz", run["commit"], prior, snapshot)
    write(out/"snapshot.json", snapshot)


def verify(out, archive, commit, prior=None, snapshot=None):
    if snapshot is None:
        snapshot = json.loads((out/"snapshot.json").read_bytes())
    plan, rows, stages = [json.loads((out/f).read_bytes())
                          for f in ("plan.json", "trials.json", "completed.json")]
    run = snapshot["run"]
    if (snapshot["schema"] != VERSION or snapshot["status"] != "passed" or snapshot["failures"]
            or snapshot["tier"] != "release" or plan["tier"] != "release" or run["dirty"]
            or not run["candidate"] or run["commit"] != commit or digest(archive) != run["packageSHA256"]
            or plan["workload"] != snapshot["workload"]):
        raise ValueError("Release evidence does not match the requested build")
    root = Path(__file__).resolve().parents[2]
    historical = run["packageSHA256"] == FIRST_ARCHIVE
    if (run.get("historicalRuntime") != (FIRST_REVISION if historical else None)
            or historical and run["runtimeSHA256"] != FIRST_RUNTIME
            or not historical and prior is None):
        raise ValueError("Unexpected historical source or missing release baseline")
    if runtime_digest(root, historical=historical) != run["runtimeSHA256"] or harness_digest(root) != run["harness"]:
        raise ValueError("Runtime or measurement sources changed")
    if sha256(inspect_package(archive, root)).hexdigest() != run["worker"]:
        raise ValueError("Worker digest differs from the release archive")
    expected = schedule("release", coverage("release"))
    if (any(plan[k] != v for k,v in expected.items()) or plan["inputs"].keys() != coverage("release").keys()
            or plan["workload"] != fingerprint({k:v for k,v in plan.items() if k != "workload"})
            or not plan["references"]["public"] or not plan["references"]["reserve"]):
        raise ValueError("Release schedule changed")
    evidence = json.loads((out/"diagnostic-trials.json").read_bytes())
    extra, checks = evidence["extra"], evidence["controls"]
    tier = TIERS["release"]
    if (stages != ["package-and-controls", "fidelity", "calibration", "paired-matrix", "concurrency",
                   "native-video", "holdout", "speech", "endurance", "verified"]
            or len(extra["http"]["trials"]) != tier.concurrency
            or len(extra["endurance"]) != tier.endurance or any(len(s["minutes"]) != 15 for s in extra["endurance"])
            or len(extra["calibration"]["memorySampler"]) != 4
            or extra["calibration"]["idleMJPerSecond"] <= 0
            or [v["sampling"] for v in extra["calibration"]["memorySampler"]] != [True,False,False,True]
            or any(v["count"] != 128 or not v["wallMS"] > 0 for v in extra["calibration"]["memorySampler"])
            or extra["replay"]["promptIDs"].keys() != FIXED.keys()
            or extra["synthesis"]["trials"].keys() != {f"{a}/{i}" for a in ("native","ollama") for i in range(1,13)}
            or any(len(ts) != tier.speech for ts in extra["synthesis"]["trials"].values())
            or sum(k.startswith("public.") for k in checks) != 144 or not checks["live.names"]
            or not all(type(v) is bool for v in checks.values())):
        raise ValueError("Incomplete diagnostic evidence")
    derived = summarize(plan, run, rows, extra, checks, prior)
    if snapshot != dict(derived, profiles=ARMS):
        raise ValueError("Derived results changed")
    for filename, renderer in [("summary.md", summary), ("measurements.md", highlights), ("comparison.svg", chart)]:
        if (out/filename).read_text() != renderer(snapshot):
            raise ValueError(f"Stale report: {filename}")


if __name__ == "__main__":
    prior = json.loads(Path(sys.argv[4]).read_bytes()) if len(sys.argv) == 5 else None
    verify(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], prior)

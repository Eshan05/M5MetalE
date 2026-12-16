"""Protocol v4 orchestration inside the disposable checkout."""
import json
import os
from pathlib import Path
import shutil
from time import perf_counter, sleep

import artifacts
from candidate import ARCHIVE
import compare
from context_curve import EXCERPTS
import diagnostics
from measurement import Conditions, llama_config, measure, output
from bench_protocol import METAL, TIERS, coverage, fingerprint, schedule, validate
from publication import finish
from results import lines, http_queue


def workloads(tier, work):
    groups = compare.matrix(tier == "release", work)
    if tier == "release":
        groups["quality"] = [t for t in groups["quality"] if t["name"] in (
            "earth-nasa", "ocr768", "asr-quiet", "asr-negation", "asr-paused")]
    if tier != "smoke":
        code = next(c["promptText"] for c in compare.collect.run.fixtures() if c["name"] == "code-review")
        lengths = EXCERPTS if tier == "release" else [2049, 32585]
        if tier == "release":
            groups["text"] = [t for t in groups["text"] if not t["name"].startswith("review-")]
            del groups["long"]
        groups["review"] = [compare.review(n, EXCERPTS[n], code) for n in lengths]
    if tier == "regression":
        groups["video"] = [dict(t, name=f"video-{i}", frames=None, expect=color)
                           for i, (t, color) in enumerate(zip(
                               compare.resolve(compare.cases("video"), None, work),
                               ("Red", "Blue", "Blue", "Red"), strict=True))]
    tasks = {t["name"]: t for ts in groups.values() for t in ts}
    kinds = {}
    for name, task in tasks.items():
        if task.get("video"):
            kinds[name] = "video"
        elif task.get("wave") or task.get("image"):
            kinds[name] = "media"
        else:
            kinds[name] = "long" if task.get("length", 0) > 2049 else "short"
    if kinds != coverage(tier) or len(tasks) != sum(map(len, groups.values())):
        raise ValueError("Fixture selection differs from the protocol")
    return tasks, kinds


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)


def calibrate(channel, conditions, task, out, llama, release):
    conditions.settle()
    compare.energy(channel)
    start = perf_counter()
    sleep(2)
    idle = sum(compare.energy(channel).values()) / (perf_counter()-start)
    controls = []
    if release:
        for i, monitor in enumerate((True, False, False, True)):
            trial = measure(METAL, task, out, f"cal-{i}", conditions, channel, llama, monitor)
            controls.append(dict(sampling=monitor, wallMS=trial["wallMS"], count=trial["count"]))
    return dict(idleMJPerSecond=idle, memorySampler=controls)


def prepare(tier, out, temp, info, baseline):
    """Freeze inputs and check the selected baseline before any timed suite."""
    work = temp / "protocol"
    work.mkdir()
    strict = tier == "release"
    if strict and info["dirty"]:
        raise ValueError("Release results require a clean source revision")
    conditions = Conditions(strict)
    conditions.settle()
    tasks, kinds = workloads(tier, work)
    reserve = {}
    if strict:
        from public_cases import disjoint, load
        panel = Path(os.environ.get("METALENGINE_PUBLIC", Path.home() / "Dev/Data/MetalEngine/public-v1")).resolve()
        holdout = Path(os.environ.get("METALENGINE_HOLDOUT", panel.with_name("holdout-v3"))).resolve()
        test = load(holdout, os.environ.get("METALENGINE_HOLDOUT_SHA256", ""))
        disjoint(load(panel), test)
        reserve = {t["name"]: t for group in test.values() for t in group}
        if len(reserve) != 25:
            raise ValueError("Incomplete holdout")
    plan = schedule(tier, kinds)
    plan["holdout"] = {name: compare.workload_digest({"case":[t]}, {"case":1}) for name,t in reserve.items()}
    plan["inputs"] = {n: compare.workload_digest({"case": [t]}, {"case": 1})
                      for n, t in tasks.items()}
    plan["references"] = dict(reserve=os.environ.get("METALENGINE_HOLDOUT_SHA256") if strict else None,
                              public=info.get("publicWorkload"),
                              tape=artifacts.digest(compare.AIR.parent / "long-context/results/q8.jsonl"),
                              prompts=fingerprint(compare.cases("prompts")))
    plan["workload"] = fingerprint(plan)
    write(out / "plan.json", plan)
    run_info = {k:info[k] for k in ("commit", "source", "runtimeSHA256", "model", "mlxModel",
                "chip", "swift", "macOS", "python", "mlx", "ollama", "packageSHA256", "started")}
    run_info.update(worker=info["artifacts"]["release"]["lfm3-check"], dirty=info["dirty"],
                    hardware=output("sysctl", "-n", "hw.model"), ramBytes=int(output("sysctl", "-n", "hw.memsize")),
                    candidate=bool(info.get("candidateSHA256")), historicalRuntime=info.get("historicalRuntime"),
                    harness=artifacts.harness_digest(compare.ROOT),
                    ollamaBinary=artifacts.digest(Path(shutil.which("ollama"))))
    previous = json.loads(baseline.read_bytes()) if baseline else None
    if previous:
        from publication import compatible
        compatible(plan, run_info, previous)
        if strict:
            shutil.copyfile(baseline, out / "baseline.json")
    llama = llama_config() if strict else None
    if llama:
        run_info.update(llamaBinary=artifacts.digest(llama.server), gguf=artifacts.GGUF, projector=artifacts.PROJECTOR)
    from video_panel import prepare as prepare_video
    movies = prepare_video(out, baseline, previous) if tier != "smoke" else None
    return work, tasks, plan, run_info, previous, conditions, llama, reserve, movies


def run(tier, out, info, prepared):
    directory = out / "diagnostics"
    work, tasks, plan, run_info, previous, conditions, llama, reserve, movies = prepared
    config = TIERS[tier]
    strict = tier == "release"
    stages = []
    def done(label):
        artifacts.verify(Path(".build/release"), info["artifacts"]["release"])
        if "diagnostics" in info["artifacts"]:
            artifacts.verify(Path(os.environ["METAL_TEST_LIB"]), info["artifacts"]["diagnostics"], testing=True)
        if artifacts.digest(directory / ARCHIVE) != run_info["packageSHA256"]:
            raise ValueError("Package drift")
        stages.append(label)
        (out / "completed.json").write_text(json.dumps(stages))

    checks = {}
    http_queue(lines(directory / "http-queue.jsonl"), {}, checks)
    video = json.loads((directory / "video-accuracy.json").read_bytes())
    if set(video) != {"typed", "spoken", "spokenMuted"} or not all(type(v) is bool for v in video.values()):
        raise ValueError("Incomplete video probes")
    checks.update({"video.endColor."+k:v for k,v in video.items()})
    extra = {}
    if strict:
        diag = json.loads((directory / "snapshot.json").read_bytes())
        if diag["status"] != "passed" or diag["run"]["packageSHA256"] != run_info["packageSHA256"]:
            raise ValueError("Full diagnostic run failed or used different bytes")
        checks.update(diag["checks"])
        extra["diagnosticMetrics"] = diag["metrics"]
        extra["live"] = [dict(clip=r["clip"], trial=r["trial"], finish_ms=r["finish_ms"],
                              correct=r["correct"], drafts=[[r["drafts"][0][0]]], delays_ms=r["delays_ms"])
                         for r in lines(directory / "listen.jsonl")]
    done("package-and-controls")
    if tier != "smoke":
        extra["replay"] = diagnostics.fidelity(work, tasks)
        done("fidelity")
    channel = compare.counters.Channels(b"Energy Model")
    extra["calibration"] = calibrate(channel, conditions, tasks["text-code"], out, llama, strict)
    done("calibration")
    rows = []
    with (out / "private.jsonl").open("x") as raw:
        for job in plan["jobs"]:
            task = tasks[job["name"]]
            print(job["name"], job["block"], *job["order"], flush=True)
            batch = []
            for engine in job["order"]:
                r = measure(engine, task, out, len(rows), conditions, channel, llama)
                r.update(engine=engine, name=job["name"], block=job["block"])
                print(json.dumps(r, allow_nan=False), file=raw, flush=True)
                r.pop("text")
                rows.append(r)
                batch.append(r)
            validate({"jobs":[job], "tier":tier}, batch)
            artifacts.verify(Path(".build/release"), info["artifacts"]["release"])
    done("paired-matrix")
    conditions.settle()
    extra["http"] = diagnostics.concurrency(directory, config.concurrency)
    conditions.read()
    done("concurrency")
    if tier != "smoke":
        from video_panel import measure_panel
        extra["nativeVideo"] = measure_panel(tier, movies, out, conditions, channel)
        done("native-video")
    if strict:
        from bench_protocol import PRIMARY, orders, SEED
        extra["holdout"] = []
        with (out / "private.jsonl").open("a") as raw:
            for name, order in zip(sorted(reserve), orders(PRIMARY, len(reserve), SEED), strict=True):
                for engine in order:
                    row = measure(engine, reserve[name], out, f"hold-{len(extra['holdout'])}", conditions, channel, llama)
                    row.update(engine=engine, name=name, block=0)
                    print(json.dumps(row, allow_nan=False), file=raw, flush=True)
                    row.pop("text")
                    extra["holdout"].append(row)
        done("holdout")
        extra["synthesis"] = diagnostics.synthesis(work, directory, config.speech, conditions)
        done("speech")
        extra["endurance"] = diagnostics.endurance(directory, config.endurance, conditions)
        done("endurance")
        if artifacts.digest(llama.server) != run_info["llamaBinary"] or llama_config() != llama:
            raise ValueError("Comparator artifacts changed")
    if compare.check_models() != run_info["mlxModel"]:
        raise ValueError("Model files changed during the run")
    if artifacts.digest(Path(shutil.which("ollama"))) != run_info["ollamaBinary"]:
        raise ValueError("Ollama changed during the run")
    done("verified")
    finish(out, plan, run_info, rows, extra, checks, previous)

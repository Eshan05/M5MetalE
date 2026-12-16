"""Separate validation clients. Their timings never stand in for a packaged CLI."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import artifacts
import compare
from bench_protocol import fingerprint, orders
from results import http_queue, lines

AIR = compare.AIR
PY = [sys.executable, "-B"]


def compile_client(src, dest):
    lib = Path(os.environ["METAL_TEST_LIB"])
    objects = sorted((lib / "MetalEngine.build").glob("*.swift.o"))
    if not objects:
        raise ValueError("No diagnostic library objects")
    bundle = "MetalEngine_MetalEngine.bundle"
    if not (dest.parent / bundle).exists():
        shutil.copytree(lib / bundle, dest.parent / bundle)
    subprocess.run(["swiftc", "-swift-version", "6", "-O", "-package-name", "metal_engine",
                    "-I", lib / "Modules", src, *objects, "-framework", "ImageIO",
                    "-framework", "CoreGraphics", "-o", dest], check=True)


def fidelity(work, tasks):
    binary = work / "fidelity"
    compile_client(compare.HERE / "Fidelity.swift", binary)
    fixed = [t for t in tasks.values() if t.get("length")]
    prompts = ""
    for task in fixed:
        request, _ = compare.CLI["render"](dict(
            messages=[dict(role="user", content=task["prompt"])], max_tokens=task["limit"]))
        prompts += json.dumps(request["pieces"]) + "\n"
    swift = subprocess.check_output([binary, "ids"], input=prompts, text=True).splitlines()
    ids = {}
    with compare.collect.worker(compare.mlx_command()) as proc:
        for t, raw in zip(fixed, swift, strict=True):
            proc.stdin.write(json.dumps([dict(prompt=t["prompt"], verifyIDs=True)]).encode() + b"\n")
            proc.stdin.flush()
            other = json.loads(proc.stdout.readline())["promptIDs"]
            if json.loads(raw) != other or len(other) != t["length"]:
                raise ValueError(f"Prompt ID mismatch for {t['name']}")
            ids[t["name"]] = fingerprint(other)

    # The replay tape comes from a previous free run and is never replaced by
    # this candidate's predictions. Include the head and argmax on every step.
    row = next(r for r in lines(AIR.parent / "long-context/results/q8.jsonl")
               if r["name"] == "fiction-analysis")
    fixture = next(t for t in compare.collect.run.fixtures() if t["name"] == row["name"])
    tape = dict(prompt=fixture["prefix"] + fixture["nextTurn"], forced=row["generated"])
    if len(tape["forced"]) != fixture["limit"]:
        raise ValueError("Incomplete replay tape")
    logits = work / "reference.f32"
    result = json.loads(subprocess.check_output([binary, "replay", logits], input=json.dumps(tape).encode()))
    cross = {}
    for name, flags in [("MLX-VLM", []), ("MLX-Q8", ["--q8"])]:
        with compare.collect.worker(compare.mlx_command(*flags)) as proc:
            request = dict(tape, reference=str(logits), predictions=result["predictions"])
            proc.stdin.write(json.dumps(dict(replay=request)).encode()+b"\n")
            proc.stdin.flush()
            comparison = json.loads(proc.stdout.readline())
        if comparison["steps"] != len(tape["forced"]):
            raise ValueError("Incomplete MLX replay")
        cross[name] = comparison
    mismatches = [i for i, (a, b) in enumerate(zip(result["predictions"], tape["forced"], strict=True))
                  if a != b]
    return dict(client=artifacts.digest(binary), promptIDs=ids, tape=fingerprint(tape), cross=cross,
                predicted=fingerprint(result["predictions"]), disagreements=mismatches,
                steps=len(tape["forced"]), gpuSeconds=result["gpuSeconds"])


def concurrency(out, rounds):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import redirect_stdout
    import runpy
    saved = sys.argv
    try:
        sys.argv = [str(AIR / "http/verify.py"), str(compare.ROOT / "metal")]
        api = runpy.run_path(sys.argv[0])
    finally:
        sys.argv = saved
    stats = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, order in enumerate(orders(["serial", "continuous"], rounds, "queue")):
            path = out / f"queue-{i}.jsonl"
            with path.open("x") as log, redirect_stdout(log):
                for arm in order:
                    args = ["--serial"] if arm == "serial" else []
                    with api["serve"](*args) as server:
                        api["trials"](server, pool, arm, 1)
            data = lines(path)
            # Reuse release checks for parity, counts and queue validation.
            controls = [r for r in lines(out / "http-queue.jsonl") if "arm" not in r]
            values = {}
            http_queue(data + controls, values, {})
            stats.append(data)
    return dict(trials=stats)


def synthesis(work, out, rounds, conditions):
    import speech
    client = work / "speech"
    compile_client(AIR / "repro/speech.swift", client)
    prompts = compare.cases("prompts")
    trials = {}
    for i, order in enumerate(orders(["native", "ollama"], rounds, "speech")):
        for arm in order:
            conditions.settle()
            native = arm == "native"
            context = (compare.collect.worker([client, "--runtime-budget"]) if native else
                       compare.collect.run.ollama_server(out / f"speech-{i}.log"))
            with context as opened:
                proc, base = (opened, None) if native else (None, opened[0])
                if native and proc.stdout.readline().strip() != b"ready":
                    raise ValueError("Speech probe failed")
                indices = [0] + list(range(1, len(prompts)))
                # Rotate the measured prompts identically for both arms after warmup.
                shift = i % (len(prompts)-1)
                indices = [0] + indices[1+shift:] + indices[1:1+shift]
                for j in indices:
                    r = speech.attempt(arm, prompts[j], speech.SEEDS[j]+i, proc, base,
                                       compare.collect.post, work / "last.wav")
                    if native and r["meta"]["budget"] != min(1600, 64 + 8 * r["meta"]["prompt_tokens"]):
                        raise ValueError("Speech diagnostic differs from the CLI frame budget")
                    if r["reason"] or not r["duration"] or not r["first"]:
                        reason = r["reason"] or "missing duration or first audio"
                        raise ValueError(f"Incomplete speech waveform ({arm}, round {i}, prompt {j}): {reason}")
                    if j:
                        trials.setdefault(f"{arm}/{j}", []).append(dict(
                            marks=r["marks"], sizes=r["sizes"], seconds=r["total"]))
                conditions.read()
    (out / "speech-trials.json").write_text(json.dumps(trials, allow_nan=False))
    return dict(client=artifacts.digest(client), trials=trials)


def endurance(out, rounds, conditions):
    # The full validation suite already produced one complete 15-minute session.
    summaries = []
    for i in range(rounds):
        if i == 0:
            folder = out / "evidence"
        else:
            folder = out / f"soak-{i}"
            conditions.settle()
            with (out / f"soak-{i}.log").open("xb") as log:
                subprocess.run(["zsh", AIR / "endurance.zsh", folder, "--four-rows"],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
            conditions.read()
        data = json.loads(subprocess.check_output([*PY, AIR / "score_endurance.py",
                         folder / "soak.jsonl", "--counters", folder / "counters.jsonl"]))
        minutes = [m["wallRate"] for m in data["minutes"]]
        if len(minutes) != 15 or data["matchingReplies"] != data["n"]:
            raise ValueError("Missing endurance minutes or replay divergence")
        summaries.append(dict(deliveredTPS=data["wallRate"], minutes=minutes,
                              tokens=data["tokens"], seconds=data["end"]-data["start"],
                              p95GapMS=data["p95ms"], gpuMJPerToken=data["device"]["gpuMillijoulesPerToken"]))
    return summaries

"""Local inference adapters. Only parent-observed text events enter streaming statistics."""
from contextlib import contextmanager, closing
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter, sleep
from types import SimpleNamespace

import artifacts
import compare
from mac_probes import power_reader, server_tree
from bench_protocol import METAL, MLX, OLLAMA, Q8, LLAMA, BF, HEAD, CACHE, fingerprint, stream_metrics

collect = compare.collect


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def llama_config():
    root = Path(os.environ.get("METALENGINE_GGUF", Path.home() / "Dev/Data/MetalEngine/gguf"))
    args = SimpleNamespace(server=Path(shutil.which("llama-server") or "llama-server").resolve(),
                           gguf=root / "text.gguf", projector=root / "media.gguf")
    if (not args.server.is_file() or artifacts.digest(args.gguf) != artifacts.GGUF
            or artifacts.digest(args.projector) != artifacts.PROJECTOR):
        raise ValueError("Expected llama-server and pinned GGUFs under METALENGINE_GGUF")
    return args


class Conditions:
    def __init__(self, strict):
        self.strict = strict
        self.probe = power_reader()

    def read(self):
        result = self.probe()
        if self.strict and (not result["ac"] or result["lowPower"] != 0):
            raise ValueError("Release run requires AC power and Low Power Mode off")
        return result

    def settle(self):
        start = perf_counter()
        state = self.read()
        while self.strict and state["thermal"] != 0:
            if perf_counter() - start > 600:
                raise RuntimeError("Thermal state did not settle within ten minutes")
            sleep(10)
            state = self.read()
        return state


def ollama_cache(log, length):
    entries = re.findall(r'msg="cache (?:hit|miss)" total=(\d+) matched=\d+ cached=(\d+) left=(\d+)',
                         log.read_text(errors="replace"))
    if len(entries) < 2 or tuple(map(int, entries[-1])) != (length, 0, length):
        raise ValueError(f"Ollama did not prove a fresh prompt in {log}")
    return 0


def metal_text(worker, task):
    wire, tools = compare.CLI["render"](dict(messages=[dict(role="user", content=task["prompt"])],
                                             max_tokens=task["limit"]))
    decoder = compare.CLI["Decoder"](tools)
    pieces = []
    with worker.turn(wire) as stream:
        for line in stream:
            if line.startswith("start "):
                _, size, cached = line.split()
            elif line.startswith("done "):
                _, reason, count = line.split()
                if reason not in ("length", "stop"):
                    raise ValueError("Incomplete MetalEngine turn")
                if int(count) != len(pieces) + int(reason == "stop"):
                    raise ValueError("MetalEngine output count differs from token stream")
                return dict(input=int(size), cached=int(cached), count=len(pieces),
                            text="".join(pieces), reason=reason)
            elif not line.startswith("peak "):
                part = decoder.push(line)
                if part:
                    task["_visible"]()
                pieces.append(part)
    raise ValueError("Incomplete MetalEngine stream")


def mlx_text(worker, task, startup=None):
    request = dict(prompt=task["prompt"], limit=task["limit"], streamPieces=True)
    if startup is not None:
        request["profileStartup"] = True
    worker.stdin.write(json.dumps([request]).encode() + b"\n")
    worker.stdin.flush()
    while True:
        event = json.loads(worker.stdout.readline())
        if "piece" not in event:
            if startup is not None:
                startup.update(event["startup"])
            return dict(input=event["inputLengths"][0], count=len(event["generated"][0]),
                        text=event["text"][0], cachePolicy="request-local")
        if event["piece"]:
            task["_visible"]()


@contextmanager
def isolated(engine, media, log, llama, startup=None):
    """Exactly one unrelated warmup, then one request, then destroy all cache state."""
    warm = dict(prompt="Explain a magnetic compass.", limit=12, _visible=lambda: None)
    if engine == LLAMA:
        from llama_cpp import server
        with server(llama, media, 32768, log) as client:
            yield client
    elif engine in (METAL, BF) and not media:
        head = ["--fast-head"] if engine == METAL else []
        with closing(compare.CLI["Worker"]("--prepared", *head, "--prefix-cache-mib=0")) as proc:
            proc.start()
            start = perf_counter()
            metal_text(proc, warm)
            warm_ms = (perf_counter()-start)*1000
            yield proc.proc.pid, lambda t: dict(metal_text(proc, t), warmupMS=warm_ms)
    elif engine in (MLX, Q8, HEAD, CACHE) and not media:
        flags = {MLX: [], Q8: ["--q8"], HEAD: ["--head-only"], CACHE: ["--cache-only"]}
        with collect.worker(compare.mlx_command(*flags[engine])) as proc:
            start = perf_counter()
            mlx_text(proc, warm, startup)
            warm_ms = (perf_counter()-start)*1000
            yield proc.pid, lambda t: dict(mlx_text(proc, t), warmupMS=warm_ms)
    else:
        with compare.worker(engine, "media" if media else "long", log, 32768, startup, raw_fixed=True) as client:
            yield client


def timed(send, task, pid, channel, tree):
    # Keep the sampler thread's startup outside the submitted-request clock.
    marks = []

    def submit():
        request = dict(task, _visible=lambda: marks.append(perf_counter()))
        compare.energy(channel)
        start = perf_counter()
        reply = send(request)
        end = perf_counter()
        energy = compare.energy(channel)
        result = dict(wallMS=(end - start)*1000, energyMJ=sum(energy.values()), **energy,
                      input=reply["input"], count=reply["count"], text=reply["text"],
                      cached=reply.get("cached"), cachePolicy=reply.get("cachePolicy", "reported"),
                      warmupMS=reply["warmupMS"], eventsMS=[(t-start)*1000 for t in marks])
        if "videoInfo" in reply:
            result["videoInfo"] = reply["videoInfo"]
        if marks:
            result["firstMS"] = result["eventsMS"][0]
        if task.get("length"):
            result.update(stream_metrics(result["eventsMS"], result["count"]))
        return result

    if tree is None:
        return submit()
    result = collect.measure(pid, submit, resident=True, tree=tree)
    result["footprintMB"] = result.pop("processPeakMB")
    result["rssMB"] = result.pop("sampledRSSMB")
    result["sampleCount"] = len(result.pop("samples"))
    result.pop("wall")
    return result


def measure(engine, task, work, index, conditions, channel, llama, monitor=True):
    media = any(task.get(k) for k in ("wave", "image", "video"))
    log = work / f"worker-{index}.log"
    conditions.settle()
    opened = perf_counter()
    with isolated(engine, media, log, llama) as (pid, send):
        startup_ms = (perf_counter()-opened)*1000
        before = conditions.settle()
        tree = server_tree(pid, engine == OLLAMA) if monitor else None
        row = timed(send, task, pid, channel, tree)
        after = conditions.read()
        if monitor and tree != server_tree(pid, engine == OLLAMA):
            raise ValueError("Server process membership changed during measurement")
        closing_at = perf_counter()
    row["teardownMS"] = (perf_counter()-closing_at)*1000
    row["startupWarmMS"] = startup_ms
    if engine == OLLAMA:
        if row["cached"] not in (None, 0):
            raise ValueError("Ollama reported cached prompt tokens")
        row["cachePolicy"] = "log"
        row["cached"] = ollama_cache(log, row["input"])
    if media:
        # The native media API buffers the reply. Compare complete answers only.
        row.pop("firstMS", None)
        row.pop("eventsMS")
    elif row["text"] and "firstMS" not in row:
        raise ValueError(f"Missing stream events from {engine}")
    if not task.get("length"):
        row.pop("eventsMS", None)
    if not row["text"].strip() and task.get("score") != "abstain":
        raise ValueError(f"Empty response from {engine}")
    if task.get("length"):
        row["mjPerToken"] = row["energyMJ"] / row["count"]
    if task.get("score") == "wer":
        row["wordError"] = compare.grade(task, row["text"])
    from public_cases import score
    correct = score(task, row["text"]) if "rule" in task else compare.correct(task, row["text"])
    row.update(before=before, after=after, replySHA256=fingerprint(row["text"]),
               correct=correct, limit=task["limit"],
               expectedInput=task.get("length"), mode="fixed" if task.get("length") else "natural")
    return row

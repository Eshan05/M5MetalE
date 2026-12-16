"""Collect new M5 samples. Keep historical reports immutable."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import json
import hashlib
import math
import platform
import subprocess
import sys
import select
import socket
from contextlib import closing
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

from grade import grade
from inputs import ROOT, cases, resolve

sys.path.insert(0, str(ROOT / "evals/long-context"))
import run

MODEL = "lfm3-omni:latest"
BIN = ROOT / ".build/release"
clock = time.perf_counter
local = build_opener(ProxyHandler({}))


def post(base, route, body):
    request = Request(base + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return local.open(request, timeout=180)


@contextmanager
def worker(command):
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        yield proc
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()
    if proc.returncode:
        raise RuntimeError(f"Worker exited with {proc.returncode}")


def measure(pid, call, *, resident=False, tree=None):
    # macOS RUSAGE_INFO_V4. Physical footprint and lifetime peak, decimal MB.
    usage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
    samples = []
    rss = []
    tree_samples = []

    def poll():
        values = (ctypes.c_uint64 * 48)()
        while True:
            if usage(pid, 4, ctypes.byref(values)) != 0:
                raise RuntimeError("Missing worker memory sample")
            samples.append([(clock() - start) * 1000, values[9] / 1e6, values[30] / 1e6])
            if resident:
                rss.append(values[8])  # ri_resident_size includes file-backed pages.
            if tree is not None:
                total = values[9]
                for child in tree - {pid}:
                    if usage(child, 4, ctypes.byref(values)) != 0:
                        raise RuntimeError("Missing server memory sample")
                    total += values[9]
                tree_samples.append(total)
            events = queue.control(None, 2)
            if any(e.filter == select.KQ_FILTER_READ for e in events):
                return

    # Darwin EVFILT_TIMER repeats on a fixed 10 ms schedule. NOTE_CRITICAL
    # minimizes coalescing. Wake the reader immediately on completion.
    reader, writer = socket.socketpair()
    with reader, writer, closing(select.kqueue()) as queue, ThreadPoolExecutor(max_workers=1) as pool:
        queue.control([
            select.kevent(1, filter=select.KQ_FILTER_TIMER, flags=select.KQ_EV_ADD,
                          fflags=0x20, data=10),
            select.kevent(reader.fileno(), filter=select.KQ_FILTER_READ, flags=select.KQ_EV_ADD),
        ], 0)
        start = clock()
        monitor = pool.submit(poll)
        try:
            row = call()
            elapsed = clock() - start
        finally:
            writer.close()
            monitor.result()
    values = (ctypes.c_uint64 * 48)()
    if not samples or usage(pid, 4, ctypes.byref(values)) != 0:
        raise RuntimeError("Missing process memory samples")
    if resident:
        row["sampledRSSMB"] = max(*rss, values[8]) / 1e6
    if tree is not None:
        if len(tree_samples) != len(samples):
            raise RuntimeError("Missing server process samples")
        row["sampledServerMB"] = max(tree_samples) / 1e6
    return dict(**row, wall=elapsed, processPeakMB=values[30] / 1e6, samples=samples,
                p95MB=sorted(x[1] for x in samples)[math.ceil(.95 * len(samples)) - 1])


def native(proc, batch):
    wire = [{k: c[k] for k in ("prompt","wave","image","video","frames","soundtrack","limit") if c.get(k) is not None}
            for c in batch]
    proc.stdin.write(json.dumps(wire).encode() + b"\n")
    proc.stdin.flush()
    reply = proc.stdout.readline()
    if not reply:
        raise RuntimeError("Native batch failed before returning JSON")
    result = json.loads(reply)
    for ids, times, first, last in zip(result["generated"], result["tokenTimesMS"],
                                       result["firstTokenMS"], result["completedMS"], strict=True):
        if (len(ids) != len(times) or times != sorted(times)
                or (times and (times[0] != first or times[-1] > last))):
            raise ValueError("Missing or inconsistent native token timestamps")
    result["count"] = sum(map(len, result["generated"]))
    return result


def chat(base, case, context=4096, *, raw_text=False):
    media = [base64.b64encode(Path(case[k]).read_bytes()).decode()
             for k in ("wave", "image") if case.get(k)]
    msg = {"role":"user", "content":case["prompt"]}
    if media:
        msg["images"] = media
    opts = dict(num_ctx=context, temperature=0, seed=42, num_predict=case["limit"])
    body = dict(model=MODEL, stream=True, options=opts)
    if raw_text:
        if media or case.get("video"):
            raise ValueError("Expected a text-only prompt")
        # Ollama's chat parser coalesces adjacent whitespace with the next piece.
        body.update(raw=True, prompt=("<|startoftext|><|im_start|>user\n" + case["prompt"] +
                    "<|im_end|>\n<|im_start|>assistant\n<think></think>"))
    else:
        body["messages"] = [msg]
    start = clock()
    first = None
    text = []
    with post(base, "/api/generate" if raw_text else "/api/chat", body) as response:
        for line in response:
            event = json.loads(line)
            if event.get("error"):
                raise RuntimeError(event["error"])
            piece = event.get("response", "") if raw_text else event.get("message", {}).get("content", "")
            if piece:
                if case.get("_visible"):
                    case["_visible"]()
                if first is None:
                    first = (clock()-start)*1000
                text.append(piece)
            if event.get("done"):
                return dict(text="".join(text), firstTextMS=first, input=event.get("prompt_eval_count"),
                            count=event.get("eval_count", 0), completionMS=(clock()-start)*1000,
                            reason=event.get("done_reason"), loadMS=event.get("load_duration", 0)/1e6,
                            cached=event.get("prompt_eval_cached_count"),
                            decodeTPS=(event["eval_count"] * 1e9 / event["eval_duration"]
                                       if event.get("eval_duration") else None))
    raise RuntimeError("Incomplete Ollama stream")


def probe(arm, batch, warm, log):
    if arm == "ollama":
        with run.ollama_server(log, parallel=len(batch)) as (base, server):
            chat(base, warm)
            pid = int(subprocess.check_output(["pgrep", "-P", str(server)]).strip())
            def send():
                with ThreadPoolExecutor(len(batch)) as pool:
                    replies = list(pool.map(lambda c: chat(base, c), batch))
                return dict(text=[r["text"] for r in replies], replies=replies,
                            count=sum(r["count"] for r in replies))
            return measure(pid, send)
    flags = ["--serial"] if arm == "serial" else []
    with worker([BIN / "lfm3-check", "--media-batch", "--token-times", *flags]) as proc:
        native(proc, [warm])
        return measure(proc.pid, lambda: native(proc, batch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["media","quality","four","video","burst","mixed","reordered","speech"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--case", help="Exact media or quality name, or speech passage number 1–12")
    parser.add_argument("--arms", nargs="+", choices=["native","serial","ollama"], default=["native"])
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--width", type=int, choices=(2,3,4), help="First N requests of a batch")
    parser.add_argument("--follow-up", action="store_true", help="Use the speech voice and budget follow-up")
    args = parser.parse_args()
    individual = args.suite in ("media", "quality")
    if args.blocks < 1 or len(set(args.arms)) != len(args.arms):
        parser.error("Choose unique arms and at least one block")
    if args.width and (individual or args.suite == "speech"):
        parser.error("--width applies to concurrent batches only")
    if args.suite == "video" and "ollama" in args.arms:
        parser.error("Video uses native frame sampling only")
    if args.suite != "speech" and (args.follow_up or (args.case and not individual)):
        parser.error("Passage selection and voice flags apply only to the documented suites")
    if args.suite == "speech" and ("serial" in args.arms or args.blocks > (2 if args.follow_up else 8)):
        parser.error("Speech supports native and ollama, up to 8 original or 2 follow-up blocks")
    run.checkpoint_tokenizer_path()
    out = args.output.resolve()
    out.mkdir()
    metadata = dict(command=sys.argv, os=platform.platform(), model=MODEL, time=time.time(),
                    power=subprocess.check_output(["pmset","-g","batt"], text=True))
    metadata["checkpoint"] = run.METADATA["checkpointManifestSHA256"]
    if any(arm != "ollama" for arm in args.arms):
        exe = BIN / ("speech-probe" if args.suite == "speech" else "lfm3-check")
        if not exe.is_file():
            parser.error(f"Build {exe.name} first. See evals/m5-air/repro/README.md")
        metadata["executableSHA256"] = hashlib.sha256(exe.read_bytes()).hexdigest()
        shaders = sorted((BIN / "MetalEngine_MetalEngine.bundle").rglob("*.metal"))
        if not shaders:
            parser.error("Missing release shaders")
        metadata["shaders"] = {str(p.relative_to(BIN)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in shaders}
    if args.suite == "speech":
        (out / "config.json").write_text(json.dumps(metadata, indent=2))
        from speech import collect
        return collect(args, out, worker, post, run.ollama_server)
    rows = cases("four" if args.suite == "reordered" else args.suite)
    if args.suite == "reordered":
        rows = [rows[i] for i in (0,2,3,1)]
    if args.width:
        rows = rows[:args.width]
    if individual:
        rows = [r for r in rows if r["name"] != "warm" and (not args.case or r["name"] == args.case)]
        if not rows:
            parser.error("No matching case")
    warm = cases("media")[-1] if individual or args.suite in ("four","reordered","video") else cases("burst")[0]
    if not args.archive and warm.get("image"):
        warm = dict(prompt="Describe the shapes.", image="shapes-512.png", wave="fox396.wav")
    metadata["warmup"] = {**warm, "limit": 2}
    (out / "config.json").write_text(json.dumps(metadata, indent=2))
    rows = resolve(rows + [warm], args.archive, out)
    warm = rows.pop()
    warm["limit"] = 2
    batches = [[row] for row in rows] if individual else [rows]
    with (out / "results.jsonl").open("x") as stream:
        for block in range(args.blocks):
            for i, batch in enumerate(batches):
                name = batch[0]["name"] if individual else args.suite
                order = args.arms[::(-1 if (i+block)%2 else 1)]
                results = {}
                for arm in order:
                    meta = dict(name=name, arm=arm, block=block, order=order)
                    try:
                        row = probe(arm, batch, warm, out / f"{block}-{i}.log")
                        if len(row["text"]) != len(batch):
                            raise RuntimeError("Wrong response count")
                        if args.suite == "quality":
                            row.update(grade(batch[0], row["text"][0]))
                    except Exception as exc:
                        print(json.dumps(dict(**meta, error=str(exc))), file=stream, flush=True)
                        raise
                    print(json.dumps({**row, **meta}), file=stream, flush=True)
                    print(name, block, arm, row["count"], "tokens", round(row["wall"],3), "s", flush=True)
                    results[arm] = row.get("generated")
                if "native" in results and "serial" in results and results["native"] != results["serial"]:
                    raise ValueError(f"Serial/batch token mismatch on {name}, block {block}")


if __name__ == "__main__":
    main()

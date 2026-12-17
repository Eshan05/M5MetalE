"""Focused M5 HTTP comparison. Each pair owns two successive, isolated servers."""
import argparse
import concurrent.futures
import contextlib
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
from statistics import median
import subprocess
import sys
import threading
import time
import urllib.request

from embedding_gemma import ROOT, MODEL, cases

sys.path[:0] = [str(ROOT / "evals" / d) for d in ("benchmarks", "m5-air/repro")]
from bench_protocol import paired
from mac_probes import power_reader

QUERIES = [
    "How do I reclaim an idle model without dropping active requests?",
    "Find the Swift implementation of a sliding attention window.",
    "What happens on a cancelled batch request?",
    "Where are chat messages authenticated?",
    "How do I test an SSE response in Python?",
    "Explain the difference between prompt processing and decode.",
    "Where is the serialized image limited to eight megabytes?",
    "Which Metal kernel handles rotary position embeddings?",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def payloads():
    examples = dict(cases())
    return dict(query=QUERIES[0], code=(ROOT / "agent/batching.py").read_text()[:640],
                document=(ROOT / "docs/USAGE.md").read_text()[:2000],
                batch=QUERIES, concurrent=QUERIES[:4], invoice=examples["invoice-q38.jpg"],
                screenshot=examples["screen1080.png"], long=examples["long"], limit=examples["limit"])


def memory(server):
    children = subprocess.check_output(["pgrep", "-P", str(server.pid)], text=True).split()
    if len(children) != 1:
        raise RuntimeError(f"Expected one inference worker, saw {len(children)}")
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    def read(pid):
        # Darwin rusage_info_v4, in bytes. Includes 16-byte UUID before integers.
        fields = (ctypes.c_uint64 * 64)()
        if lib.proc_pid_rusage(int(pid), 4, ctypes.byref(fields)):
            raise ProcessLookupError(pid)
        return dict(pid=int(pid), current=fields[9], peak=fields[30])
    return dict(server=read(server.pid), worker=read(children[0]))


@contextlib.contextmanager
def launch(engine, cli, out, block):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    host = f"127.0.0.1:{port}"
    base = "http://" + host
    env = dict(os.environ)
    key = secrets.token_hex(32)
    headers = {"Content-Type": "application/json"}
    if engine == "metal":
        cmd = [cli, "serve", "--embeddings-only", "--port", str(port)]
        env["METALENGINE_KEY"] = key
        headers["Authorization"] = "Bearer " + key
        health, route = "/v1/models", "/v1/embeddings"
    else:
        cmd = ["ollama", "serve"]
        env.update(OLLAMA_HOST=host, OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1")
        health, route = "/api/version", "/api/embed"
    with (out / f"{block}-{engine}.log").open("x") as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic()+15
            while True:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Server failed to start")
                try:
                    with urllib.request.urlopen(urllib.request.Request(base+health, headers=headers), timeout=1) as r:
                        version = json.load(r)
                    break
                except OSError:
                    time.sleep(.025)
            yield server, base+route, headers, version
        finally:
            server.terminate()
            server.wait(timeout=15)


def measure(engine, url, headers, data, concurrent, pool):
    def one(value):
        body = dict(model=MODEL, input=value)
        if engine == "ollama":
            body.update(truncate=False, options=dict(num_ctx=8192))
        return urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    requests = [one(item) for item in data] if concurrent else [one(data)]
    gate = threading.Barrier(4, timeout=10) if concurrent else None
    def call(request):
        if gate:
            gate.wait()
        start = time.perf_counter_ns()
        with urllib.request.urlopen(request, timeout=120) as r:
            result = json.load(r)
        end = time.perf_counter_ns()
        if engine == "metal":
            rows = result["data"]
            if [x["index"] for x in rows] != list(range(len(rows))):
                raise ValueError("Order error")
            return start, end, result["usage"]["prompt_tokens"], [x["embedding"] for x in rows]
        return start, end, result["prompt_eval_count"], result["embeddings"]
    replies = list(pool.map(call, requests)) if concurrent else [call(requests[0])]
    elapsed = (max(r[1] for r in replies)-min(r[0] for r in replies))/1e6
    vectors = [v for r in replies for v in r[3]]
    expected = len(data) if isinstance(data, list) else 1
    if len(vectors) != expected or any(len(v)!=768 or not abs(math.hypot(*v)-1)<1e-5 for v in vectors):
        raise ValueError("Invalid vectors")
    return dict(ms=elapsed, client_ms=[(r[1]-r[0])/1e6 for r in replies],
                tokens=[r[2] for r in replies], count=expected), vectors


def schedule(block, repeat_limit=False):
    yield "first", "query"
    for _ in range(3):
        yield "warmup", "query"
    for _ in range(3):
        yield "query", "query"
        yield "code", "code"
    for _ in range(2):
        yield "document", "document"
        yield "batch", "batch"
        yield "concurrent", "concurrent"
    yield "first_image", "invoice"
    for _ in range(2):
        yield "invoice", "invoice"
        yield "screenshot", "screenshot"
    yield "long", "long"
    if repeat_limit or block >= 8:
        yield "limit", "limit"


def run(cli, out, repeat_limit=False):
    power = power_reader()
    inputs = payloads()
    root = Path(os.getenv("OLLAMA_MODELS", Path.home()/".ollama/models"))
    manifest = root / "manifests/registry.ollama.ai/library/embeddinggemma-2/440m"
    fingerprint = digest(manifest.read_bytes())
    binary = cli.parent/".build/release/lfm3-check"
    meta = dict(model=MODEL, manifest=fingerprint, worker=digest(binary.read_bytes()),
                launcher=digest(cli.read_bytes()), ollama=digest(Path(shutil.which("ollama")).read_bytes()),
                machine=subprocess.check_output(["sysctl","-n","hw.model","machdep.cpu.brand_string","hw.memsize"],text=True),
                os=os.uname().release, inputs=inputs, context=8192, repetitions=10, repeat_limit=repeat_limit)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out/"setup.json").write_text(json.dumps(meta))
    shutil.copy2(__file__, out/"runner.py")
    with (out/"rows.jsonl").open("x") as raw, concurrent.futures.ThreadPoolExecutor(4) as pool:
        for block in range(10):
            arms = ("metal","ollama") if block%2 == 0 else ("ollama","metal")
            ref = {}
            for index, engine in enumerate(arms):
                if digest(manifest.read_bytes()) != fingerprint:
                    raise RuntimeError("Changed model")
                with launch(engine, cli, out, block) as (server, url, headers, version):
                    print(block, engine, power(), flush=True)
                    for seq,(label, name) in enumerate(schedule(block, repeat_limit)):
                        state = power()
                        row,vs = measure(engine,url,headers,inputs[name],name=="concurrent",pool)
                        row.update(block=block, engine=engine, seq=seq, label=label, before=state,
                                   after=power(), version=version)
                        if label in ("first","first_image","long","limit") or seq in (15,20):
                            row.update(memory(server))
                        if index == 0:
                            ref[seq] = (row["tokens"],vs)
                        else:
                            counts, other = ref[seq]
                            row["cosines"] = [math.fsum(x*y for x,y in zip(a,b))/(math.hypot(*a)*math.hypot(*b))
                                              for a,b in zip(vs,other,strict=True)]
                            if counts != row["tokens"] or min(row["cosines"]) < .995:
                                raise ValueError((label, counts, row))
                        print(json.dumps(row),file=raw,flush=True)
                        if block==0:
                            print(label, round(row["ms"],1), row["tokens"],flush=True)
    return summarize(out)


def summarize(out):
    rows = [json.loads(s) for s in (out/"rows.jsonl").read_text().splitlines()]
    repeat_limit = json.loads((out/"setup.json").read_text()).get("repeat_limit", False)
    expected = [(b,e,i,k) for b in range(10) for e in ("metal","ollama") for i,(k,_) in enumerate(schedule(b, repeat_limit))]
    if sorted(expected)!=sorted((r["block"],r["engine"],r["seq"],r["label"]) for r in rows):
        raise ValueError("Incomplete run")
    def summarize_case(key, items, value):
        by_engine = {}
        for arm in ("metal","ollama"):
            groups = {}
            for r in items:
                if r["engine"]==arm:
                    groups.setdefault(r["block"],[]).append(value(r))
            by_engine[arm] = {b: median(v) for b,v in groups.items()}
        stats = paired(by_engine["ollama"], by_engine["metal"])
        stats.update({arm: median(g.values()) for arm,g in by_engine.items()})
        print(key,stats)
        return stats
    report = {}
    for label in dict.fromkeys(r["label"] for r in rows):
        items = [r for r in rows if r["label"]==label]
        report[label] = summarize_case(label,items,lambda r:r["ms"])
        samples = [r for r in items if "worker" in r]
        if samples:
            key = label+"_peak_MB"
            report[key] = summarize_case(key, samples, lambda r: r["worker"]["peak"]/1e6)
        if label in ("batch", "concurrent"):
            rates = {}
            for arm in ("metal", "ollama"):
                group = [r for r in items if r["engine"] == arm]
                rates[arm] = 1000 * sum(r["count"] for r in group) / sum(r["ms"] for r in group)
            report[label]["vectors_per_second"] = rates
    cos = [c for r in rows for c in r.get("cosines",[])]
    report["checks"] = dict(vectors=len(cos),min_cosine=min(cos), calls_per_arm=sum(len(r["client_ms"]) for r in rows)//2)
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cli",type=Path,default=ROOT/"metal")
    parser.add_argument("--repeat-limit", action="store_true", help="include the 8192-token case in all ten pairs")
    args=parser.parse_args()
    run(args.cli.resolve(), args.output, args.repeat_limit)

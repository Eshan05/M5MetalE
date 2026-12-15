#!/usr/bin/env python3
"""Replay or score the archived 32K LFM3 Omni evaluation."""
import argparse
from contextlib import contextmanager
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METADATA = json.loads((HERE / "manifest.json").read_text())
MODEL = METADATA["model"]


def fixtures(path=None):
    fixture = path or HERE / "cases.json.gz"
    data = gzip.decompress(fixture.read_bytes())
    if path is None and hashlib.sha256(data).hexdigest() != METADATA["fixtureSHA256"]:
        raise ValueError("Archived fixture digest mismatch")
    cases = json.loads(data)
    for case in cases:
        if len(case["prefix"]) + len(case["nextTurn"]) + case["limit"] > 32768:
            raise ValueError(f"Case exceeds the 32K context: {case['name']}")
    return cases


def checkpoint_tokenizer_path():
    model, tag = MODEL.split(":")
    root = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models"))
    manifest_bytes = (root / "manifests/registry.ollama.ai/library" / model / tag).read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != METADATA["checkpointManifestSHA256"]:
        raise ValueError("Installed checkpoint manifest differs from the recorded one")
    manifest = json.loads(manifest_bytes)
    layer = next(x for x in manifest["layers"] if x.get("name") == "tokenizer.json")
    path = root / "blobs" / layer["digest"].replace(":", "-")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != METADATA["checkpointTokenizerSHA256"]:
        raise ValueError("Installed checkpoint tokenizer differs from the recorded one")
    return path


def tokenizer():
    return json.loads(checkpoint_tokenizer_path().read_bytes())


def decode(ids, checkpoint):
    inverse = {i: word for word, i in checkpoint["model"]["vocab"].items()}
    specials = {token["id"] for token in checkpoint["added_tokens"]}
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    symbols = {chr(byte): byte for byte in visible}
    symbols.update({chr(256 + i): byte for i, byte in enumerate(sorted(set(range(256)) - visible))})
    return bytes(symbols[c] for i in ids if i not in specials for c in inverse[i]).decode(errors="replace")


def run_native(cache, cases, output, repeats):
    with tempfile.TemporaryDirectory(prefix="lfm3-eval-", dir=output.parent) as folder:
        work = Path(folder)
        build = work / "build"
        if "METAL_TEST_LIB" not in os.environ:
            subprocess.run(["swift", "build", "-c", "release", "-Xswiftc", "-enable-testing",
                            "--package-path", ROOT, "--scratch-path", build], check=True)
        release = Path(os.environ.get("METAL_TEST_LIB", build / "release"))
        objects = sorted((release / "MetalEngine.build").glob("*.swift.o"))
        if not objects:
            raise FileNotFoundError("SwiftPM MetalEngine release objects")
        binary = work / "benchmark"
        subprocess.run(["swiftc", "-swift-version", "6", "-O", "-I", release / "Modules",
                        HERE / "benchmark.swift", *objects, "-framework", "ImageIO",
                        "-framework", "CoreGraphics", "-o", binary], check=True)
        (work / "cases.json").write_text(json.dumps(cases))
        with output.open("w") as stream:
            subprocess.run([binary], cwd=work, stdout=stream, check=True,
                           env={**os.environ, "CACHE":cache, "TRIALS":"1", "REPLAYS":str(repeats),
                                "BENCH_PAUSE":"3", "NSUnbufferedIO":"YES"})


@contextmanager
def ollama_server(log, parallel=1):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{listener.getsockname()[1]}"
    with log.open("w") as stream:
        host = subprocess.Popen(["ollama", "serve"], stdout=stream, stderr=stream, start_new_session=True,
                                env={**os.environ, "OLLAMA_HOST":address, "OLLAMA_NO_CLOUD":"1",
                                     "OLLAMA_NUM_PARALLEL":str(parallel), "OLLAMA_DEBUG":"1"})
        try:
            base = "http://" + address
            for _ in range(100):
                if host.poll() is not None:
                    raise RuntimeError(f"Ollama exited before listening. See {log}")
                try:
                    with urlopen(base + "/api/version", timeout=1) as response:
                        print(f"Ollama {json.load(response)['version']} on {address}", flush=True)
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError(f"Ollama did not start. See {log}")
            yield base, host.pid
        finally:
            if host.poll() is None:
                os.killpg(host.pid, signal.SIGTERM)
                try:
                    host.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(host.pid, signal.SIGKILL)
                    host.wait()


def generate(base, text, count, expected):
    request = dict(model=MODEL, raw=True, stream=True, prompt=text,
                   options={"num_ctx":32768, "temperature":0, "seed":42, "num_predict":count})
    start = time.monotonic()
    first = last = None
    final = None
    chunks = []
    with urlopen(Request(base + "/api/generate", json.dumps(request).encode(),
                         {"Content-Type":"application/json"}), timeout=240) as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("error"):
                raise RuntimeError(row["error"])
            if row.get("response"):
                last = time.monotonic()
                if first is None:
                    first = last
                chunks.append(row["response"])
            if row.get("done"):
                final = row
    if final is None or first is None:
        raise ValueError("Incomplete response")
    if expected is not None and final["prompt_eval_count"] != expected:
        raise ValueError(f"Expected {expected} prompt tokens, got {final['prompt_eval_count']}")
    n = final["eval_count"]
    return dict(ttftMS=(first-start)*1000, count=n, text="".join(chunks),
                decodeRate=(n-1)/(last-first) if n > 1 and last > first else None)


def runner_peak_mb(pid):
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    peaks = []
    for child in subprocess.run(["pgrep","-P",str(pid)],capture_output=True,text=True).stdout.split():
        usage = (ctypes.c_uint64 * 48)()
        if lib.proc_pid_rusage(int(child),4,ctypes.byref(usage)) == 0:
            peaks.append(usage[30] / 1e6)
    return max(peaks,default=None)


def run_ollama(cases, output):
    with ollama_server(output.with_suffix(".log")) as (base, pid), output.open("w") as stream:
        generate(base,"Count from one to ten.",1,None)
        for case in cases:
            prefix = generate(base,case["prefixText"],1,len(case["prefix"]))
            time.sleep(3)
            row = generate(base,case["promptText"],case["limit"],len(case["prefix"])+len(case["nextTurn"]))
            stream.write(json.dumps(dict(name=case["name"],trial=0,prefixMS=prefix["ttftMS"],
                                         peakMB=runner_peak_mb(pid),**row))+"\n")
            stream.flush()


def passes(case, text):
    if case["name"] == "mid-window-format":
        try:
            return json.loads(text) == {"error":case["expected"][0]}
        except ValueError:
            return False
    if case["exact"]:
        return text.strip().strip(" .`'\"").casefold() == case["expected"][0].casefold()
    return all(re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)",text,re.I) for s in case["expected"])


def score(paths, fixture):
    cases = {case["name"]:case for case in fixtures(fixture)}
    checkpoint = None
    buckets = {}
    for path in paths:
        for row in map(json.loads,path.open()):
            case = cases[row.get("case",row.get("name"))]
            engine = row.get("engine",path.stem)
            text = row.get("text")
            if text is None:
                if checkpoint is None:
                    checkpoint = tokenizer()
                text = decode(row["generated"],checkpoint)
            count = row.get("outputTokens",row.get("count",len(row.get("generated",[]))))
            value = (passes(case,text),row["decodeRate"] if count>=96 else None)
            buckets.setdefault((case["name"],engine),[]).append(value)
    for (name,engine),values in buckets.items():
        rates = [speed for _,speed in values if speed is not None]
        print(name, engine, f"quality {sum(p for p,_ in values)}/{len(values)}",
              f"{statistics.median(rates):.2f} tok/s" if rates else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures",type=Path,help="Generated gzip fixture archive")
    sub = parser.add_subparsers(dest="mode",required=True)
    for mode in ("native","ollama"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--case",action="append",default=[])
        cmd.add_argument("--output",required=True,type=Path)
        if mode == "native":
            cmd.add_argument("--cache",choices=("f16","q8"),default="q8")
            cmd.add_argument("--repeats",type=int,default=3)
    cmd = sub.add_parser("score")
    cmd.add_argument("results",type=Path,nargs="*",default=[HERE / "results/scored.jsonl"])
    args = parser.parse_args()
    if args.mode == "score":
        score(args.results,args.fixtures)
        return
    tokenizer()
    cases = fixtures(args.fixtures)
    if args.case:
        cases = [c for c in cases if c["name"] in args.case]
        if len(cases) != len(set(args.case)):
            parser.error("Unknown case")
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    if args.mode == "native":
        if args.repeats < 1:
            parser.error("--repeats requires a positive integer")
        run_native(args.cache,cases,output,args.repeats)
    else:
        run_ollama(cases,output)


if __name__ == "__main__":
    main()

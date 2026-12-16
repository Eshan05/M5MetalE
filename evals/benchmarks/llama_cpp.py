"""Run the precision panel with MetalEngine and llama-server on the same checkpoint."""
import argparse
import base64
import contextlib
import csv
import json
from http.client import HTTPConnection, HTTPException
import socket
from pathlib import Path
import subprocess
import tempfile
import time

from artifacts import digest, runtime_digest
import compare as bench
from observations import AIR, FIELDS
from once import cases, power, q8_schedule
from artifacts import GGUF, PROJECTOR


class UnixHTTP(HTTPConnection):
    """A fresh local connection for every request, bypassing proxies and DNS."""
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


@contextlib.contextmanager
def request(path, endpoint, data=None, timeout=180):
    with contextlib.closing(UnixHTTP(path, timeout)) as connection:
        if data is None:
            connection.request("GET", endpoint)
        else:
            connection.request("POST", endpoint, json.dumps(data), {"Content-Type":"application/json"})
        with connection.getresponse() as reply:
            if reply.status != 200:
                raise HTTPException(f"llama.cpp {endpoint} returned HTTP {reply.status}")
            yield reply


def payload(marker, task):
    media = [base64.b64encode(Path(task[k]).read_bytes()).decode()
             for k in ("wave", "image") if task.get(k)]
    prompt = ("<|startoftext|><|im_start|>user\n" + marker * len(media) + task["prompt"] +
              "<|im_end|>\n<|im_start|>assistant\n<think></think>")
    if media:
        prompt = dict(prompt_string=prompt, multimodal_data=media)
    data = dict(prompt=prompt, n_predict=task["limit"], temperature=0, cache_prompt=False, stream=True,
                logit_bias=[[t, False] for t in (124899, 125012, 125015, 125032)])
    return data


def completion(path, marker, task):
    start = time.perf_counter()
    text, times = [], []
    with request(path, "/completion", payload(marker, task)) as reply:
        for line in reply:
            if time.perf_counter()-start > 180:
                raise TimeoutError("llama.cpp completion exceeded 180 seconds")
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event["stop"]:
                break
            times.append(time.perf_counter())
            if event["content"] and task.get("_visible"):
                task["_visible"]()
            text.append(event["content"])
        else:
            raise ValueError("Incomplete llama.cpp stream")
    timings = event.get("timings", {})
    count = event.get("tokens_predicted", timings.get("predicted_n"))
    cached = timings.get("cache_n", event.get("tokens_cached_before_prompt"))
    if (not times or event.get("truncated") or cached != 0
            or type(count) is not int or count <= 0 or timings.get("predicted_n", count) != count):
        raise ValueError("Failed, truncated or cached llama.cpp response")
    return dict(text="".join(text), input=event["tokens_evaluated"], count=count, cached=cached,
                firstTextMS=(times[0]-start)*1000,
                decodeTPS=(len(times)-1)/(times[-1]-times[0]) if len(times)==count and count>1 else None)


@contextlib.contextmanager
def server(args, media, context, log):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp, log.open("w") as console:
        sock = str(Path(tmp) / "worker.sock")
        cmd = [args.server, "--offline", "-m", args.gguf, "--host", sock, "--no-ui", "-c", str(context),
               "-np", "1", "-ngl", "all", "--no-cache-prompt", "--cache-ram", "0", "-lv", "4"]
        cmd.extend(["--mmproj", args.projector] if media else ["--no-mmproj"])
        with subprocess.Popen(cmd, stdout=console, stderr=console) as proc:
            try:
                for _ in range(240):
                    if proc.poll() is not None:
                        raise RuntimeError(f"llama-server failed to start. See {log}")
                    if Path(sock).exists():
                        try:
                            with request(sock, "/health", timeout=4):
                                break
                        except (OSError, HTTPException):
                            pass
                    time.sleep(.12)
                else:
                    raise TimeoutError("llama-server failed to start")
                with request(sock, "/props") as reply:
                    props = json.load(reply)
                if media and not all(props["modalities"][k] for k in ("vision", "audio")):
                    raise ValueError("Missing audio or vision input support")
                marker = props["media_marker"] if media else ""
                started = time.perf_counter()
                completion(sock, marker, dict(prompt="Explain a magnetic compass.", limit=12))
                warm_ms = (time.perf_counter()-started)*1000
                def send(task):
                    return dict(completion(sock, marker, task), warmupMS=warm_ms)
                yield proc.pid, send
            finally:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def measure(args):
    if digest(args.gguf) != GGUF or digest(args.projector) != PROJECTOR:
        raise ValueError("Expected the pinned LFM3 NVFP4 and input projector files")
    out = args.output
    out.mkdir(mode=0o700)
    worker = bench.collect.BIN / "lfm3-check"
    meta = dict(worker=digest(worker), gguf=GGUF, projector=PROJECTOR,
                model=bench.collect.run.METADATA["checkpointManifestSHA256"],
                runtimeSHA256=runtime_digest(bench.ROOT), server=digest(args.server),
                schedule=[], workload=json.loads((AIR / "mlx-q8.json").read_bytes())["workload"])
    channel = bench.counters.Channels(b"Energy Model")
    with tempfile.TemporaryDirectory(dir=out) as tmp, (out / "requests.jsonl").open("x") as raw:
        tasks = {t["name"]: t for group in cases(Path(tmp)).values() for t in group}
        for group, block, engine, batch in q8_schedule(tasks):
            if engine == "MLX-Q8":
                continue
            if args.memory_only and group != "media" and batch[0]["name"] != "review-32585":
                continue
            context = 32768 if group == "long" else 4096
            log = out / f"server-{block}.log"
            if engine == "MLX-VLM":
                engine = "llama.cpp"
                run = server(args, group == "media", context, log)
            else:
                run = bench.worker(engine, group, log, context)
            meta["schedule"].append([group, engine, [t["name"] for t in batch], power().splitlines()[0]])
            with run as (pid, send):
                for t in batch:
                    bench.energy(channel)
                    r = bench.collect.measure(pid, lambda: send(t), resident=args.memory_only)
                    r.update(bench.energy(channel))
                    r.pop("samples")
                    r.update(engine=engine, name=t["name"], correct=bench.correct(t, r["text"]))
                    print(json.dumps(r, allow_nan=False), file=raw, flush=True)
                    print(engine, t["name"], r["input"], r["count"], round(r["wall"], 3), r["correct"], flush=True)
    if digest(worker) != meta["worker"]:
        raise ValueError("MetalEngine changed during collection")
    stem = "llama-cpp-memory" if args.memory_only else "llama-cpp"
    path = out / (stem + ".csv")
    with path.open("x") as f:
        fields = ["engine", "name", "input", "count", "processPeakMB", "sampledRSSMB"] if args.memory_only else FIELDS
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(map(json.loads, (out / "requests.jsonl").read_text().splitlines()))
    meta.update(csvSHA256=digest(path), rowsSHA256=digest(out / "requests.jsonl"))
    (out / (stem + ".json")).write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("projector", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--memory-only", action="store_true", help="Also sample resident bytes on media and 32K")
    measure(parser.parse_args())

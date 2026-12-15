"""Run the precision panel with MetalEngine and llama-server on the same checkpoint."""
import argparse
import base64
import contextlib
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import time

from artifacts import digest, runtime_digest
import compare as bench
from observations import AIR, FIELDS
from once import cases, power, q8_schedule
from prepare_gguf import GGUF, PROJECTOR


def completion(client, marker, task):
    start = time.perf_counter()
    media = [base64.b64encode(Path(task[k]).read_bytes()).decode()
             for k in ("wave", "image") if task.get(k)]
    prompt = ("<|startoftext|><|im_start|>user\n" + marker * len(media) + task["prompt"] +
              "<|im_end|>\n<|im_start|>assistant\n<think></think>")
    if media:
        prompt = dict(prompt_string=prompt, multimodal_data=media)
    data = dict(prompt=prompt, n_predict=task["limit"], temperature=0, cache_prompt=False, stream=True,
                logit_bias=[[t, False] for t in (124899, 125012, 125015, 125032)])
    command = client + ["http://localhost/completion", "-H", "Content-Type: application/json", "-d", "@-"]
    text, times = [], []
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as curl:
        with curl.stdin:
            curl.stdin.write(json.dumps(data).encode())
        for line in curl.stdout:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event["stop"]:
                break
            times.append(time.perf_counter())
            text.append(event["content"])
        else:
            raise ValueError("Incomplete llama.cpp stream")
    if curl.returncode or not times or event.get("truncated") or event.get("timings", {}).get("cache_n", 0) > 0:
        raise ValueError("Failed, truncated or cached llama.cpp response")
    return dict(text="".join(text), input=event["tokens_evaluated"], count=len(times),
                firstTextMS=(times[0]-start)*1000,
                decodeTPS=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 else None)


@contextlib.contextmanager
def server(args, media, context, log):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp, log.open("w") as console:
        sock = str(Path(tmp) / "worker.sock")
        cmd = [args.server, "--offline", "-m", args.gguf, "--host", sock, "--no-ui", "-c", str(context),
               "-np", "1", "-ngl", "all", "--no-cache-prompt", "--cache-ram", "0", "-lv", "4"]
        cmd.extend(["--mmproj", args.projector] if media else ["--no-mmproj"])
        client = ["curl", "-fsSN", "--max-time", "180", "--unix-socket", sock]
        with subprocess.Popen(cmd, stdout=console, stderr=console) as proc:
            try:
                for _ in range(240):
                    if proc.poll() is not None:
                        raise RuntimeError(f"llama-server failed to start. See {log}")
                    if Path(sock).exists() and not subprocess.run(client + ["http://localhost/health"],
                                                                  capture_output=True, timeout=4).returncode:
                        break
                    time.sleep(.12)
                else:
                    raise TimeoutError("llama-server failed to start")
                props = json.loads(subprocess.check_output(client + ["http://localhost/props"]))
                if media and not all(props["modalities"][k] for k in ("vision", "audio")):
                    raise ValueError("Missing audio or vision input support")
                marker = props["media_marker"] if media else ""
                completion(client, marker, dict(prompt="Explain a magnetic compass.", limit=12))
                yield proc.pid, lambda task: completion(client, marker, task)
            finally:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()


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

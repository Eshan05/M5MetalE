"""Serial, warmed, same-request comparisons. Keep the full answers in local JSONL."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
AIR = HERE.parent / "m5-air"
ROOT = HERE.parents[1]
sys.path.insert(0, str(AIR / "repro"))
import collect
import counters
from grade import grade
from inputs import cases, resolve

CLI = runpy.run_path(str(ROOT / "metal"))
MLX = Path(os.environ.get("MLX_VLM_HOME", Path.home() / "Dev/Tools/mlx-vlm")).resolve()
PYTHON = MLX / ".venv/bin/python"
MODEL = MLX / "models/lfm3-omni"
ARCHIVE = Path(os.environ.get("METALENGINE_ARCHIVE", Path.home() / "Dev/Data/MetalEngine/m5-air-202612/runs.zip")).resolve()
ENGINES = ("MetalEngine", "Ollama", "MLX-VLM")


def check_models(directory=MODEL):
    tokenizer = collect.run.checkpoint_tokenizer_path()
    store = tokenizer.parents[1]
    model, tag = collect.run.MODEL.split(":")
    manifest = json.loads((store / "manifests/registry.ollama.ai/library" / model / tag).read_bytes())
    for layer in manifest["layers"]:
        with (store / "blobs" / layer["digest"].replace(":", "-")).open("rb") as stream:
            if "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() != layer["digest"]:
                raise ValueError("Corrupt Ollama model layer")
    template = (directory / "chat_template.jinja").read_bytes()
    if hashlib.sha256(template).hexdigest() != "ea74cc1d14319ed436dc0f37632893004d436913113e7605267f2b01694d65e4":
        raise ValueError("MLX-VLM prompt template does not match the benchmark")
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix in (".safetensors", ".json"):
            digest.update(path.relative_to(directory).as_posix().encode())
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    if digest.hexdigest() != "e459833dac73a6ad1ee4077b5307579d6aac632d08faa538e4a49144f4ef2f82":
        raise ValueError("Missing or different MLX-VLM LFM3 Omni conversion under " + str(directory))
    return digest.hexdigest()


def matrix(full, out):
    text = [dict(name="text-control", prompt="What is 17 plus 25? Respond with the number only.",
                 limit=12, score="number", expect="42")]
    media = {t["name"]: t for t in cases("media") if t["name"] != "warm"}
    media.update({t["name"]: t for t in cases("quality")})
    text.extend([
        dict(name="text-code", length=29, limit=128, prompt="Write a self-contained Python implementation of topological sorting with detailed comments and include four unit tests."),
        dict(name="text-explain", length=34, limit=128, prompt="Give a detailed explanation of why SIMD does not make every program faster, with three examples and counterexamples."),
    ])
    if not full:
        selected = [media[name] for name in ("shapes1024", "mixed-amount", "asr-negation")]
        return {"text": text[:2], "media": resolve(selected, None, out)}

    code = next(t["promptText"] for t in collect.run.fixtures() if t["name"] == "code-review")
    for length, end in ((2049, 6887), (32585, 126658)):
        prompt = ("Review the following code excerpt.\n" + code[184:end] +
                  "\nExplain the control flow, enumerate at least eight edge cases and give detailed "
                  "regression tests. Use concrete examples and include test code.")
        text.append(dict(name=f"review-{length}", length=length, prompt=prompt, limit=128))
    resolved = resolve(list(media.values()), ARCHIVE, out)
    energy_names = {"shapes1024", "screen-highlight", "spoken-jpeg", "mixed-amount"}
    video = [dict(t, name=f"video-{i}", frames=None, expect=color)
             for i, (t, color) in enumerate(zip(resolve(cases("video"), None, out),
                                              ("Red", "Blue", "Blue", "Red"), strict=True))]
    return {"text": text[1:4], "long": text[4:], "control": text[:1],
            "media": [t for t in resolved if t["name"] in energy_names],
            "quality": [t for t in resolved if t["name"] not in energy_names], "video": video}


@contextlib.contextmanager
def worker(engine, group, log, context):
    warm = dict(prompt="Explain a magnetic compass.", limit=12)
    if engine == "Ollama":
        with collect.run.ollama_server(log) as (url, server):
            def send(t):
                return collect.chat(url, t, context)
            send(warm)
            pid = int(subprocess.check_output(["pgrep", "-P", str(server)]))
            yield pid, send
    elif engine == "MetalEngine" and group in ("text", "long", "control"):
        with contextlib.closing(CLI["Worker"]("--prepared", "--fast-head", "--stats", "--prefix-cache-mib=0")) as w:
            def send(t):
                answer, r = CLI["stream"](w, [dict(role="user", content=t["prompt"])], t["limit"], False)
                if r["cached"]:
                    raise ValueError("Unexpected text prefix reuse")
                return dict(text=answer, count=r["streamed"], input=r["prompt"], firstTextMS=r["first_ms"], decodeTPS=r["tok_s"])
            w.start()
            send(warm)
            yield w.proc.pid, send
    else:
        if engine in ("MLX-VLM", "MLX-Q8"):
            command = [PYTHON, "-B", HERE / "vlm.py", MODEL]
            if engine == "MLX-Q8":
                command.append("--q8")
        else:
            command = [collect.BIN / "lfm3-check", "--media-batch", "--token-times"]
        with collect.worker(command) as w:
            def send(t):
                r = collect.native(w, [t])
                return dict(text=r["text"][0], count=r["count"], input=r["inputLengths"][0],
                            firstTextMS=r["firstTokenMS"][0],
                            decodeTPS=((r["count"]-1)*1000 / (r["tokenTimesMS"][0][-1]-r["firstTokenMS"][0])
                                       if r["count"] > 1 else None))
            send(warm)
            yield w.pid, send


def energy(channel):
    d = {key + counters.string(counters.unit(value)): counters.integer(value, 0)
         for key, value in channel.changes() if key in ("GPU Energy", "CPU Energy", "DRAM")}
    return dict(gpuMJ=d["GPU EnergynJ"] / 1e6, cpuMJ=d["CPU EnergymJ"], dramMJ=d["DRAMmJ"])


def correct(task, text):
    if task["name"] == "shapes1024":
        return text.strip() == "There are 2 shapes; the square is blue."
    if "expect" in task:
        return grade({"score": "exact", **task}, text)["ok"]
    return None


ROUNDS = {"text": 8, "long": 2, "control": 1, "media": 6, "quality": 3, "video": 2}


def workload_digest(groups, rounds=ROUNDS):
    # Ignore temporary directory names, bind comparisons to actual prompts and fixture bytes.
    records = []
    for group, tasks in groups.items():
        for task in tasks:
            row = dict(task)
            for field in ("wave", "image", "video"):
                if row.get(field):
                    row[field] = hashlib.sha256(Path(row[field]).read_bytes()).hexdigest()
            records.append((group, rounds[group], row))
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def schedule(groups, full):
    for group, tasks in groups.items():
        engines = ENGINES[::2] if group == "video" else ENGINES
        for i in range(ROUNDS[group] if full else 1):
            k = (i // 2) % len(engines)
            order = engines[k:] + engines[:k]
            n = (i // 2) % len(tasks)
            seq = tasks[n:] + tasks[:n]
            for engine in (order[::-1] if i % 2 else order):
                yield group, i, engine, (seq[::-1] if i % 2 else seq)


def compare(groups, full, out):
    channel = counters.Channels(b"Energy Model")
    with (out / "requests.jsonl").open("x") as log:
        for group, block, engine, tasks in schedule(groups, full):
            print(group, block, engine, flush=True)
            context = 32768 if group == "long" else 4096
            with worker(engine, group, out / f"{group}-{block}.log", context) as (pid, send):
                for task in tasks:
                    energy(channel)
                    r = collect.measure(pid, lambda: send(task))
                    r.update(energy(channel))
                    r.pop("samples")
                    row = dict(group=group, block=block, engine=engine, name=task["name"],
                               correct=correct(task, r["text"]), **r)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)


def mlx_controls(out):
    """Additional MLX comparators for the release burst and speech clients."""
    with (out / "mlx.jsonl").open("x") as log, collect.worker([PYTHON, "-B", HERE / "vlm.py", MODEL]) as proc:
        def request(body):
            proc.stdin.write(json.dumps(body).encode() + b"\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        def record(name, row):
            row.pop("samples")
            print(json.dumps(dict(name=name, **row), allow_nan=False), file=log, flush=True)

        # Frozen 32K tasks include templates and controls. Do not format twice.
        for case in collect.run.fixtures():
            ids = case["prefix"] + case["nextTurn"]
            request_body = [dict(rawIDs=ids, prompt="", limit=case["limit"])]
            r = collect.measure(proc.pid, lambda: request(request_body))
            if r["inputLengths"] != [len(ids)] or not r["text"][0].strip():
                raise ValueError("Invalid MLX long-context reply")
            record("context", dict(case=case["name"], **r))

        for name in ("burst", "mixed", "width2", "width3"):
            tasks = cases(name)
            body = dict(burst=[dict(prompt=t["prompt"], limit=t["limit"]) for t in tasks])
            request(body)
            for _ in range(2):
                r = collect.measure(proc.pid, lambda: request(body))
                if (r["inputs"] != sum(len(t["ids"]) for t in tasks) or len(r["text"]) != len(tasks)
                        or not all(r["text"]) or r["count"] != sum(t["limit"] for t in tasks)):
                    raise ValueError(f"Unmatched MLX-VLM batch {name}")
                record(name, r)

        for design in cases("design")[:2]:
            for idx in design["order"]:
                seed = [12,42,17,33,44,55,66,77,88,99,111,307,413][idx] + design["offset"]
                body = dict(speech=cases("prompts")[idx], seed=seed)
                r = collect.measure(proc.pid, lambda: request(body))
                if idx:
                    record("speech", dict(index=idx, **r))

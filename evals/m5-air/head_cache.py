"""Compare opt-in head reuse with repacking on the same release worker. Emits JSONL."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "evals/m5-air/repro")]
import collect
import serve
from protocol import render


def turn(worker, prompt, limit):
    request, _ = render(dict(messages=[dict(role="user", content=prompt)], max_tokens=limit))
    with worker.turn(request) as lines:
        events = [s for s in lines if s.startswith(("bytes ", "control ", "done "))]
    if not events or not events[-1].startswith("done ") or len(events) < 2:
        raise RuntimeError("Incomplete worker response")
    return hashlib.sha256("\n".join(events).encode()).hexdigest(), len(events) - 1


def sample(setting):
    os.environ["METALENGINE_HEAD_CACHE"] = str(setting)
    worker = serve.Worker("--prepared", "--fast-head", "--prefix-cache-mib=0")
    try:
        start = time.perf_counter()
        worker.start()
        ready = time.perf_counter()
        warm, _ = turn(worker, "Explain a magnetic compass.", 12)
        warmed = time.perf_counter()

        def answer():
            digest, events = turn(worker, "Write a standalone binary search in Python. "
                                         "Include tests and discuss the complexity.", 128)
            return dict(digest=digest, events=events)

        result = collect.measure(worker.proc.pid, answer, resident=True)
        result.pop("samples")
        return dict(result, warmDigest=warm, readyMS=(ready-start)*1000, warmedMS=(warmed-start)*1000)
    finally:
        worker.close()


def run(folder, pairs):
    cache = folder / "heads"
    worker_sha = hashlib.sha256(serve.WORKER.read_bytes()).hexdigest()
    reference = None

    def check(arm, setting, block=None):
        nonlocal reference
        row = sample(setting)
        answer = row["warmDigest"], row["digest"], row["events"]
        if reference is None:
            reference = answer
        if answer != reference:
            raise ValueError(f"Worker output changed in {arm} block {block}")
        print(json.dumps(dict(row, arm=arm, block=block, workerSHA256=worker_sha)), flush=True)

    check("disabled", "0")
    if cache.exists():
        raise ValueError("Unexpected write")
    check("populate", cache)
    entry, = cache.iterdir()
    if entry.stat().st_mode & 0o077 or cache.stat().st_mode & 0o077:
        raise ValueError("Cache permissions too broad")
    original = entry.stat().st_ino
    digest = hashlib.sha256(entry.read_bytes()).digest()
    for block in range(pairs):
        arms = [("off", "0"), ("hit", cache)]
        for arm, setting in reversed(arms) if block % 2 else arms:
            check(arm, setting, block)
            if entry.stat().st_ino != original:
                raise ValueError("Valid cache rebuilt")
    for damage in ("bit-flip", "truncate"):
        with entry.open("r+b") as stream:
            if damage == "truncate":
                stream.truncate(4096)
            else:
                stream.seek(1024)
                byte = stream.read(1)[0]
                stream.seek(1024)
                stream.write(bytes([byte ^ 1]))
        check(damage, cache)
        if hashlib.sha256(entry.read_bytes()).digest() != digest:
            raise ValueError(f"Failed to repair {damage}")
    check("unavailable", entry / "not-a-directory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("use an even number of pairs for balanced order")
    base = Path(os.environ.get("BENCHMARK_WORK", Path.home() / "Dump/Scratch"))
    with tempfile.TemporaryDirectory(prefix="metale-head-", dir=base) as tmp:
        run(Path(tmp), args.pairs)

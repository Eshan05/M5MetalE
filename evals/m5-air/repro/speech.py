"""Speech client timers end before writing recordings or analyzing the signal."""
import array
from contextlib import ExitStack
import json
import struct
import subprocess
import sys
import time
import wave

from inputs import ROOT, cases

SEEDS = [12,42,17,33,44,55,66,77,88,99,111,307,413]


def attempt(arm, prompt, seed, proc, base, post, path):
    chunks, marks = [], []
    meta = {}
    reason = ""
    start = time.perf_counter()

    def receive(chunk):
        marks.append(time.perf_counter() - start)
        chunks.append(chunk)

    if arm == "native":
        proc.stdin.write(f"{seed}\t{prompt}\n".encode())
        proc.stdin.flush()
        while True:
            size, = struct.unpack("<I", proc.stdout.read(4))
            if not size:
                break
            chunk = proc.stdout.read(size)
            if len(chunk) != size:
                raise RuntimeError("Truncated speech frame")
            receive(chunk)
        total = time.perf_counter() - start
        meta = json.loads(proc.stdout.readline())
        reason = meta["failure"]
    else:
        body = dict(model="lfm3-omni:latest", input=prompt, voice="default", response_format="pcm")
        with post(base, "/v1/audio/speech", body) as response:
            while chunk := response.read(3840 if chunks else 2880):
                receive(chunk)
            total = time.perf_counter() - start
    raw = b"".join(chunks)
    if not chunks or len(chunks[0]) != 2880 or len(raw) % 2:
        reason = reason or "invalid PCM"
    pcm = array.array("h", raw[:len(raw)//2*2])
    if not any(pcm):
        reason = reason or "silent"
    if meta and meta["samples"] != len(pcm):
        reason = reason or "sample count mismatch"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 24000, 0, "NONE", "PCM"))
        w.writeframes(raw)
    ready = deficit = 0
    for mark, chunk in zip(marks, chunks):
        deficit = max(deficit, mark - marks[0] - ready)
        ready += len(chunk) / 48000
    return dict(total=total, first=marks[0] if marks else None, duration=len(pcm)/24000,
                deficit=deficit, marks=marks, sizes=[len(c)//2 for c in chunks],
                clip=sum(abs(x)>=32767 for x in pcm), seed=seed if meta else None,
                reason=reason, meta=meta, filename=path.name)


def stop(proc):
    proc.terminate()
    proc.wait()


def collect(args, out, worker, post, server):
    prompts = cases("prompts")
    selected = int(args.case) if args.case else None
    if selected is not None and not 1 <= selected < len(prompts):
        raise ValueError("Speech case must be 1 through 12")
    flags = ["--follow-up"] if args.follow_up else []
    failed = 0
    with (out / "results.jsonl").open("x") as stream:
        for design in cases("design")[:args.blocks]:
            block = design["block"] + (8 if args.follow_up else 0)
            load = 0 if args.follow_up else design["load"]
            with ExitStack() as stack:
                for _ in range(load):
                    script = "import hashlib\nb=bytes(131072)\nwhile True: hashlib.sha256(b).digest()"
                    stack.callback(stop, subprocess.Popen([sys.executable, "-c", script]))
                base = proc = None
                if "ollama" in args.arms:
                    base, _ = stack.enter_context(server(out / f"ollama-{block}.log"))
                if "native" in args.arms:
                    proc = stack.enter_context(worker([ROOT / ".build/release/speech-probe", *flags]))
                    if proc.stdout.readline().strip() != b"ready":
                        raise RuntimeError("Speech probe failed during setup")
                for i in design["order"]:
                    if selected and i not in (0, selected):
                        continue
                    order = ["native","ollama"] if i in design["metalFirst"] else ["ollama","native"]
                    for arm in order:
                        if arm not in args.arms:
                            continue
                        meta = dict(block=block, load=load, idx=i, arm=arm)
                        path = out / f"{block}-{arm}-{i:02d}.wav"
                        try:
                            row = attempt(arm, prompts[i], SEEDS[i]+design["offset"], proc, base, post, path)
                        except Exception as exc:
                            print(json.dumps(dict(**meta, error=str(exc))), file=stream, flush=True)
                            raise
                        print(json.dumps(dict(**meta, **row)), file=stream, flush=True)
                        print(block, arm, i, row["reason"] or "complete", flush=True)
                        failed += bool(row["reason"])
    if failed:
        raise RuntimeError(f"{failed} speech failures recorded")

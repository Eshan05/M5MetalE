"""Replay an interleaved chat and a branching system prompt against serial workers."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))
from protocol import render


def turn(worker, messages, limit):
    body, _ = render(dict(messages=messages, max_tokens=limit))
    payload = (json.dumps(body) + "\n").encode()
    start = time.monotonic()
    worker.stdin.write(payload)
    worker.stdin.flush()
    status, count, cached = worker.stdout.readline().split()
    if status != b"start":
        raise RuntimeError("Worker rejected input")
    events = []
    peak = None
    while True:
        line = worker.stdout.readline()
        if line.startswith((b"bytes ", b"control ")):
            if not events:
                first = time.monotonic() - start
            events.append(line)
        elif line.startswith(b"peak "):
            peak = float(line.split()[1])
        elif line.startswith(b"done ") and events and peak:
            break
        else:
            raise RuntimeError(f"Unexpected worker event {line!r}")
    raw = b"".join(base64.b64decode(e.split()[1]) for e in events if e.startswith(b"bytes "))
    digest = hashlib.sha256(b"".join(events) + line).hexdigest()
    return dict(role="assistant", content=raw.decode()), (int(count), int(cached), round(first * 1000, 3), peak, digest)


def user(text):
    return dict(role="user", content=text)


def run(binary, budget, index, rows, head, long_interruption=False):
    flags = ["--prepared", "--stats", f"--prefix-cache-mib={budget}"]
    if head == "nvfp4":
        flags.append("--fast-head")
    with subprocess.Popen([binary, "--agent-worker", *flags], stdin=-1, stdout=-1) as worker:
        if worker.stdout.readline().strip() != b"ready":
            raise RuntimeError("Worker startup failed")
        turn(worker, [user("Name a color.")], 6)
        log = "".join(f"Log {j}: drive checked.\n" for j in range(rows))
        a = [user(f"Report {index}\n{log}Respond with only OK.")]
        b = [user("What is the capital of Germany? Reply with one word.")]
        if long_interruption:
            b = [user(f"Audit {index}\n{log.replace('drive', 'disk')}Respond with only OK.")]
        reply, _ = turn(worker, a, 12)
        _, interrupt = turn(worker, b, 10)
        if long_interruption and (interrupt[1] or interrupt[0] < 32_000):
            raise ValueError(f"Expected a cold 32K interruption, got {interrupt[:2]}")
        followup = a + [reply, user("What did the log say happened? One brief sentence.")]
        _, resumed = turn(worker, followup, 24)
        if long_interruption:
            return dict(interrupt=interrupt, resume=resumed)
        system = dict(role="system", content="Read the records.\n" + log)
        turn(worker, [system, user("Name the last log number.")], 10)
        _, shared = turn(worker, [system, user("Which device was checked? One word.")], 16)
        return dict(resume=resumed, shared=shared)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / ".build/release/lfm3-check")
    parser.add_argument("--before", type=Path, help="Optional unmodified release worker")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--rows", type=int, default=165)
    parser.add_argument("--head", choices=["nvfp4", "bf16"], default="nvfp4")
    parser.add_argument("--budget-mib", type=int, default=64)
    parser.add_argument("--max-overhead-pct", type=float, help="Fail if any paired worker peak exceeds this overhead")
    parser.add_argument("--long-interruption", choices=["hit", "miss"],
                        help="Replace the short interruption with a separate 32K chat and assert the expected resume")
    args = parser.parse_args()
    if not 0 < args.budget_mib <= 4096 or min(args.rows, args.rounds) < 1:
        parser.error("Use a 1–4096 MiB budget and positive row and round counts")
    enabled = args.budget_mib
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["round","head","path","mib","prompt","cached","first_ms","worker_peak_mb","events_sha256"])
    for i in range(args.rounds):
        results = {}
        for budget in ([0, enabled] if i % 2 == 0 else [enabled, 0]):
            binary = args.binary if budget else args.before or args.binary
            results[budget] = run(binary.resolve(), budget, i, args.rows, args.head, bool(args.long_interruption))
            for name, data in results[budget].items():
                writer.writerow([i, args.head, name, budget, *data])
                sys.stdout.flush()
        for name, before in results[0].items():
            after = results[enabled][name]
            if before[0] != after[0] or before[-1] != after[-1]:
                raise ValueError(f"Output mismatch at {i} {name}")
            expect_hit = name != "interrupt" and args.long_interruption != "miss"
            if before[1] or not 0 <= after[1] < after[0] or bool(after[1]) != expect_hit:
                raise ValueError(f"Unexpected reuse at {i} {name}: {before[1]} vs {after[1]}")
            if expect_hit and after[0] >= 32_000 and after[1] < 32_000:
                raise ValueError(f"Expected near-limit reuse at {i} {name}, got {after[1]}")
        if args.max_overhead_pct is not None:
            peaks = {key: max(data[3] for data in paths.values()) for key, paths in results.items()}
            overhead = 100 * (peaks[enabled] / peaks[0] - 1)
            if overhead > args.max_overhead_pct:
                raise ValueError(f"Round {i} peak overhead {overhead:.2f}% exceeds {args.max_overhead_pct}%")

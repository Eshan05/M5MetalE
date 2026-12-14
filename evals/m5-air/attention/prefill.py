"""Time warm, uncached prompts with two release workers. Emit matched pairs as CSV."""
import base64
import csv
import json
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "agent"))
from protocol import render


def request(worker, payload):
    start = time.monotonic()
    worker.stdin.write(payload)
    worker.stdin.flush()
    header = worker.stdout.readline().split()
    if len(header) != 3 or header[0] != b"start" or header[2] != b"0":
        raise RuntimeError(f"Expected uncached input, got {header}")
    events = []
    while True:
        line = worker.stdout.readline().strip()
        elapsed = (time.monotonic() - start) * 1000
        if line.startswith((b"bytes ", b"control ")):
            if not events:
                first = elapsed
            events.append(line)
        elif line.startswith(b"done ") and events:
            return (int(header[1]), events, line), first, elapsed
        elif not line.startswith(b"peak "):
            raise RuntimeError(f"Unexpected worker output {line!r}")


def prompts():
    screen = ["Read these colors and name the last one." + " blue" * (i * 32) + " red."
              for i in range(16)]
    logs = ["Read the log below and report the last value in one sentence.\n" +
            "\n".join(f"Sample {j} had a pressure of {4 + j % 50} units." for j in range(n))
            for n in (1, 4, 9, 13, 16, 21, 26, 27, 28, 31, 32, 35, 42, 60, 82)]
    return [("screen", screen, 4, 6), ("log", logs, 20, 4)]


def compare(paths, writer):
    for suite, cases, limit, rounds in prompts():
        with ExitStack() as stack:
            workers = []
            for binary in paths:
                proc = stack.enter_context(subprocess.Popen(
                    [binary, "--agent-worker", "--prepared", "--fast-head", "--stats"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE))
                if proc.stdout.readline() != b"ready\n":
                    raise RuntimeError(f"Worker failed to start: {binary}")
                workers.append(proc)
            for turn in range(-2, rounds):
                for pos in range(len(cases)):
                    i = (turn * 3 + pos) % len(cases)
                    body, _ = render(dict(messages=[dict(role="user", content=cases[i])],
                                          max_tokens=limit))
                    payload = (json.dumps(body) + "\n").encode()
                    first = (i + turn) % 2
                    pair = {arm: request(workers[arm], payload) for arm in (first, 1 - first)}
                    if pair[0][0] != pair[1][0]:
                        raise ValueError(f"Output changed at {suite} {i}, round {turn}")
                    if turn >= 0:
                        n, events, _ = pair[0][0]
                        answer = b"".join(base64.b64decode(e[6:]) for e in events if e.startswith(b"bytes "))
                        times = [round(pair[arm][field], 3) for field in (1, 2) for arm in (0, 1)]
                        writer.writerow([suite, n, turn, first, *times, answer.decode(errors="replace")])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Pass baseline and candidate lfm3-check paths")
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow("suite,tokens,round,first_arm,old_first_ms,new_first_ms,old_wall_ms,new_wall_ms,reply".split(","))
    compare(sys.argv[1:], output)

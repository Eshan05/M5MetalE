"""Paired HTTP regression check for short queries arriving during indexing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import median
from threading import Event
import time

from embedding_bench import digest, launch, memory, paired, payloads, power_reader
from embedding_gemma import MODEL, ROOT, request


def trial(cli, out, name, block, jobs, queries, clients, power):
    with launch("metal", cli, out, f"{block}-{name}") as (server, url, headers, _):
        key = headers["Authorization"].split()[1]

        def call(value, event=None):
            start = time.monotonic_ns()
            if event is not None:
                event.set()
            result = request(url, dict(model=MODEL, input=value), key)
            end = time.monotonic_ns()
            return start, (end-start)/1e6, result

        refs = [call(q)[2] for q in queries]
        # Warm vision, long text and the first round of resource allocation.
        call(jobs["image"])
        call(jobs["8k"])
        for label, value in jobs.items():
            state = power()
            _, solo, reference = call(value)
            event = Event()
            background = clients.submit(call, value, event)
            if not event.wait(5):
                raise TimeoutError("Background client failed to start")
            delay = (0.15, 0.32, 0.47, 0.61, 0.76)[block % 5]
            time.sleep(solo * delay / 1000)
            width = 1 if block % 2 == 0 else 3
            indices = [(block + j) % len(queries) for j in range(width)]
            arrivals = [clients.submit(call, queries[i]) for i in indices]
            replies = [f.result() for f in arrivals]
            start, elapsed, result = background.result()
            if result != reference or any(item[2] != refs[i] for item, i in zip(replies, indices)):
                raise ValueError(f"Overlapping output changed in {name} {label} block {block}")
            offsets = [(item[0]-start)/1e6 for item in replies]
            if min(offsets) < 0 or max(offsets) >= elapsed:
                raise ValueError("Foreground missed the background request")
            row = dict(block=block, arm=name, label=label, solo=solo, busy=elapsed,
                       arrivals=offsets, queries=[r[1] for r in replies],
                       before=state, after=power(), **memory(server))
            yield row, (reference, refs)


def summarize(rows, out):
    report = {}
    for label in sorted({r["label"] for r in rows}):
        data = [r for r in rows if r["label"] == label]
        stats = {}
        times = {}
        for arm in ("control", "candidate"):
            group = [r for r in data if r["arm"] == arm]
            times[arm] = {r["block"]: r["solo"] for r in group}
            ms = sorted(v for r in group for v in r["queries"])
            stats[arm] = dict(index_ms=median(times[arm].values()), busy_ms=median(r["busy"] for r in group),
                              count=len(ms), query_ms=median(ms), p95_ms=ms[math.ceil(.95*len(ms))-1],
                              max_ms=max(ms), peak_MB=median(r["worker"]["peak"]/1e6 for r in group))
        stats["uncontended_speedup"] = paired(times["control"], times["candidate"])
        stats["within_budget"] = stats["uncontended_speedup"]["ratio"] >= 1/1.05
        report[label] = stats
        print(label, stats, flush=True)
    (out/"summary.json").write_text(json.dumps(report, indent=2)+"\n")


def run(args):
    out = args.output
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    paths = dict(control=args.control.resolve(), candidate=args.cli.resolve())
    inputs = payloads()
    jobs = {"image": inputs["invoice"], "documents": [inputs["document"]]*8, "8k": inputs["limit"]}
    # Different contents with matching lengths expose stale workspace reads.
    queries = [" red"*7, " blue"*7, " green"*7, inputs["query"]]
    meta = dict(blocks=args.blocks, jobs=jobs, queries=queries,
                binaries={k: digest((p.parent/".build/release/lfm3-check").read_bytes()) for k,p in paths.items()})
    (out/"setup.json").write_text(json.dumps(meta))
    power = power_reader()
    rows = []
    with ThreadPoolExecutor(4) as clients, (out/"rows.jsonl").open("x") as raw:
        for block in range(args.blocks):
            expected = {}
            for name in (list(paths) if block % 2 == 0 else list(reversed(paths))):
                for row, outputs in trial(paths[name], out, name, block, jobs, queries, clients, power):
                    if expected.setdefault(row["label"], outputs) != outputs:
                        raise ValueError(f"Builds disagree in block {block} on {row['label']}")
                    rows.append(row)
                    print(json.dumps(row), file=raw, flush=True)
            print(f"Completed pair {block+1}/{args.blocks}", flush=True)
    summarize(rows, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--cli", type=Path, default=ROOT/"metal")
    parser.add_argument("--blocks", type=int, default=10)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    run(args)

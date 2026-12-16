"""Private real-worker diagnostic. Never use repeated-process observations as release trials."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import artifacts
import bench_protocol as protocol
import compare
import measurement as m


def run_group(engine, mode, tasks, cache, log, conditions, channel):
    media = bool(tasks[0].get("image") or tasks[0].get("wave"))
    samples = []
    details = {}
    before = conditions.settle()
    with compare.mlx_bytecode(None if mode == "original" else cache):
        start = perf_counter()
        with m.isolated(engine, media, log, None, details) as (pid, send):
            warmed = perf_counter()
            tree = m.server_tree(pid, engine == m.OLLAMA)
            for task in tasks:
                row = m.timed(send, task, pid, channel, tree)
                if tree != m.server_tree(pid, engine == m.OLLAMA):
                    raise ValueError("Server membership changed")
                if engine == m.OLLAMA:
                    try:
                        if row["cached"] not in (None, 0):
                            raise ValueError("Ollama reported cached prompt tokens")
                        row["cached"] = m.ollama_cache(log, row["input"])
                    except ValueError:
                        if mode != "reuse":
                            raise
                        row["cached"] = row["cached"] or "miss-unverified"
                if row["cached"] not in (0,None) and mode != "reuse":
                    raise ValueError("Cache hit in a fresh worker")
                if not row["text"].strip() or (task.get("length") and row["count"] != 128):
                    raise ValueError("Incomplete response")
                row["correct"] = compare.correct(task, row["text"])
                row["replySHA256"] = protocol.fingerprint(row.pop("text"))
                row.pop("eventsMS")
                samples.append(dict(name=task["name"], **row))
            end = perf_counter()
        closed = perf_counter()
    return dict(engine=engine, mode=mode, before=before, after=conditions.read(),
                startupWarmMS=(warmed-start)*1000, teardownMS=(closed-end)*1000,
                elapsedMS=(closed-start)*1000, details=details, requests=samples)


def signature(row):
    return (row["input"], row["count"], row["replySHA256"], row["correct"])


def summary(rows):
    control, candidate = {}, {}
    mismatches = []
    for group in rows:
        if "pair" not in group:
            continue
        index = group["pair"]
        (control if group["mode"]=="original" else candidate)[index] = group
    if not control or control.keys() != candidate.keys():
        raise ValueError("Unpaired bytecode comparison")
    for index, old in control.items():
        new = candidate[index]
        a,b = old["requests"][0], new["requests"][0]
        if (old["engine"], a["name"], signature(a)) != (new["engine"], b["name"], signature(b)):
            mismatches.append(index)
    def durations(groups,key):
        return {k:g[key] for k,g in groups.items()}
    reuse = []
    for panel in (0,1):
        for engine in protocol.PRIMARY:
            chosen = [r for r in rows if r.get("panel")==panel and r["engine"]==engine]
            shared, = [r for r in chosen if r["mode"]=="reuse"]
            separate = [r for r in chosen if r["mode"]=="fresh"]
            baseline = [r["requests"][0] for r in separate]
            current = shared["requests"]
            if len(baseline)!=3 or [r["name"] for r in baseline]!=[r["name"] for r in current]:
                raise ValueError("Incomplete worker comparison")
            reuse.append(dict(panel=panel, engine=engine,
                freshMS=sum(r["elapsedMS"] for r in separate), reuseMS=shared["elapsedMS"],
                outputChanges=[i for i,(a,b) in enumerate(zip(baseline,current)) if signature(a)!=signature(b)],
                isolationFailures=[i for i,r in enumerate(current) if r["cached"] not in (0,None)],
                footprintDeltaMB=[b["footprintMB"]-a["footprintMB"] for a,b in zip(baseline,current)]))
    return dict(pairs=len(control), mismatches=mismatches, reuse=reuse,
                startupWarm=protocol.paired(durations(control,"startupWarmMS"),
                                            durations(candidate,"startupWarmMS")),
                total=protocol.paired(durations(control,"elapsedMS"),durations(candidate,"elapsedMS")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", OLLAMA_NO_CLOUD="1", HF_HUB_DISABLE_TELEMETRY="1",
                      NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    out = args.out.resolve()
    out.mkdir(mode=0o700)
    conditions = m.Conditions(True)
    channel = compare.counters.Channels(b"Energy Model")
    info = dict(mlxModel=compare.check_models(), harness=artifacts.harness_digest(compare.ROOT),
                worker=artifacts.digest(m.collect.BIN/"lfm3-check"), hardware=m.output("sysctl","-n","hw.model"),
                python=m.output(compare.PYTHON,"-V"), platform=m.output("sw_vers","-productVersion"))
    rows = []
    with TemporaryDirectory(dir=out) as tmp, (out/"groups.jsonl").open("x") as fp:
        work = Path(tmp)
        cache = work/"bytecode"
        start = perf_counter()
        info["mlx"] = compare.mlx_version(cache)
        info["primeMS"] = (perf_counter()-start)*1000
        info["cacheBytes"] = sum(p.stat().st_size for p in cache.rglob("*.pyc"))
        (out/"setup.json").write_text(json.dumps(info,indent=2))
        groups = compare.matrix(False,work)
        control, code = groups["text"]
        image, mixed, speech = groups["media"]
        def run(engine, mode, tasks, **labels):
            print(len(rows),engine,mode,*(t["name"] for t in tasks),flush=True)
            row = run_group(engine,mode,tasks,cache,work/f"{len(rows)}.log",conditions,channel)
            rows.append(dict(row, **labels))
            print(json.dumps(rows[-1],allow_nan=False), file=fp,flush=True)

        cases = [(arm,t) for t in (control,code) for arm in (m.MLX,m.Q8,m.HEAD,m.CACHE)]
        cases.extend([(m.MLX,image), (m.Q8,mixed), (m.MLX,speech), (m.Q8,control)])
        for i, ((engine,task), order) in enumerate(zip(cases,protocol.orders(
                ["original","primed"],len(cases),protocol.SEED),strict=True)):
            for mode in order:
                run(engine,mode,[task],pair=i)
        panels = ([control,code,control],[image,mixed,speech])
        orders = protocol.orders(protocol.PRIMARY,len(panels),protocol.SEED)
        for i, (tasks, engines) in enumerate(zip(panels,orders,strict=True)):
            for engine in engines:
                for mode in (["fresh","reuse"] if i==0 else ["reuse","fresh"]):
                    for batch in ([tasks] if mode=="reuse" else [[t] for t in tasks]):
                        run(engine,mode,batch,panel=i)
    report = summary(rows)
    if info["harness"] != artifacts.harness_digest(compare.ROOT):
        raise ValueError("Benchmark code changed during the diagnostic")
    if info["worker"] != artifacts.digest(m.collect.BIN/"lfm3-check") or info["mlxModel"] != compare.check_models():
        raise ValueError("Worker or weights changed")
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    if report["mismatches"]:
        raise ValueError("Bytecode comparison changed output")


if __name__=="__main__":
    main()

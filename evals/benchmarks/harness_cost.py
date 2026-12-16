"""Offline harness costs on macOS. No model, build, network service or release evidence."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter as clock, process_time

import artifacts
import bench_protocol as protocol
from diagnostic_stats import higher
import llama_cpp
import measurement as m

PYTHON = [sys.executable, "-I", "-S", "-B", "-u", "-c"]


def elapsed(fn, *args):
    start = clock()
    value = fn(*args)
    return (clock()-start)*1000, value


def environment():
    return dict(time=datetime.now().astimezone().isoformat(),
                power=m.output("pmset", "-g", "batt").splitlines()[0],
                mode=[s.strip() for s in m.output("pmset", "-g").splitlines() if "powermode" in s])


def setup(channel):
    """Component timings overlap in scope. Do not sum rows as a total."""
    directory = m.compare.ROOT / ".build/release"
    tests = {
        "powerState": m.Conditions(False).read,
        "energyRead": lambda: m.compare.energy(channel),
        "emptyChild": lambda: subprocess.run(["/usr/bin/true"], check=True),
        "pythonChild": lambda: subprocess.run(PYTHON + ["pass"], check=True),
    }
    if all((directory / p).exists() for p in ("lfm3-check", "metal-engine", "MetalEngine_MetalEngine.bundle/Shaders")):
        files = artifacts.inventory(directory)
        tests["verifyLocalBuild"] = lambda: artifacts.verify(directory, files)
    with m.collect.worker(PYTHON + ["import sys;sys.stdin.read()"]) as child:
        tests["serverTree"] = lambda: m.server_tree(child.pid, False)
        samples = {name: [] for name in tests}
        rng = Random(protocol.SEED)
        for i in range(-3, 60):
            for name in rng.sample(list(tests), len(tests)):
                ms, result = elapsed(tests[name])
                if name == "serverTree" and result != {child.pid}:
                    raise ValueError("Wrong mock process tree")
                if i >= 0:
                    samples[name].append(ms)
    return samples


# The producer records the system monotonic clock just before each pipe write.
# Absolute deadlines avoid accumulating 128 independent sleep overshoots.
STREAM = """
import json, sys, time
for line in sys.stdin:
    step = json.loads(line)[0]["period"]
    start = time.perf_counter()
    marks = []
    for i in range(128):
        delay = start + i*step - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        marks.append(time.perf_counter())
        print('{"piece":"a"}')
    print(json.dumps(dict(inputLengths=[29], generated=[[1]*128], text=["a"*128], sent=marks)))
"""


def streams(channel):
    rows = []
    with m.collect.worker(PYTHON + [STREAM]) as proc:
        def send(t):
            proc.stdin.write(json.dumps([dict(period=t["period"])]).encode()+b"\n")
            proc.stdin.flush()
            while True:
                event = json.loads(proc.stdout.readline())
                if "piece" not in event:
                    break
                received.append(clock())
                t["_visible"]()
            sent.extend(event["sent"])
            return dict(input=event["inputLengths"][0], count=len(event["generated"][0]),
                        text=event["text"][0], warmupMS=1)

        for period, pairs in [(0, 60), (.001, 20), (.010, 10)]:
            for block in range(-1, pairs):
                for monitor in ((True, False) if block % 2 else (False, True)):
                    sent, received = [], []
                    cpu = process_time()
                    outer, trial = elapsed(m.timed, send, dict(length=29, period=period), proc.pid,
                                           channel, {proc.pid} if monitor else None)
                    cpu = (process_time()-cpu)*1000
                    lag = [(b-a)*1000 for a,b in zip(sent, received, strict=True)]
                    if len(lag) != 128 or min(lag) < 0 or trial["text"] != "a"*128:
                        raise ValueError("Invalid synthetic stream")
                    if block >= 0:
                        rows.append(dict(periodMS=period*1000, block=block, sampler=monitor,
                            parentCpuMS=cpu, wrapperMS=outer-trial["wallMS"], wallMS=trial["wallMS"],
                            samples=trial.get("sampleCount",0), receiveLagMS=lag,
                            rateErrorPct=100*(trial["decodeTPS"]*(sent[-1]-sent[0])/127-1)))
    return rows


# Reply to identical requests on a private Unix socket only. No TCP listener.
SERVER = r"""
from http.server import BaseHTTPRequestHandler
import socketserver,sys
reply = (b'data: {"stop":false,"content":"a"}\n\n'*128 +
         b'data: {"stop":true,"tokens_predicted":128,"tokens_evaluated":29,"tokens_cached_before_prompt":0}\n\n')
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)
    def log_message(self, *args): pass
with socketserver.UnixStreamServer(sys.argv[1], Handler) as server:
    print("ready")
    server.serve_forever()
"""


@contextmanager
def responder():
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        path = str(Path(root)/"mock.sock")
        with subprocess.Popen(PYTHON + [SERVER,path], stdout=subprocess.PIPE) as proc:
            try:
                if proc.stdout.readline() != b"ready\n":
                    raise RuntimeError("Synthetic responder failed")
                yield path
            finally:
                proc.terminate()
                proc.wait(timeout=5)


def transport():
    rows = []
    with responder() as path:
        client = ["curl","-q","-fsSN","--max-time","5","--unix-socket",path]
        task = dict(prompt="a"*96, limit=128)
        def legacy():
            command = client + ["http://localhost/completion", "-H", "Content-Type: application/json", "-d", "@-"]
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                with proc.stdin:
                    proc.stdin.write(json.dumps(llama_cpp.payload("",task)).encode())
                for line in proc.stdout:
                    if line.startswith(b"data: "):
                        event = json.loads(line[6:])
                        if event["stop"]:
                            break
                        if event["content"]:
                            task["_visible"]()
                else:
                    raise ValueError("Incomplete synthetic response")
            if proc.returncode or event["tokens_predicted"] != 128:
                raise ValueError("curl control failed")
        methods = dict(curl=legacy, direct=lambda: llama_cpp.completion(path,"",task))
        for block in range(-4,60):
            for method in (list(methods) if block%2 else reversed(methods)):
                marks = []
                task["_visible"] = lambda: marks.append(clock())
                t = clock()
                methods[method]()
                end = clock()
                if len(marks) != 128:
                    raise ValueError("Incomplete synthetic HTTP response")
                if block >= 0:
                    rows.append(dict(block=block, method=method, firstMS=(marks[0]-t)*1000,
                                     wallMS=(end-t)*1000))
    return rows


def synthetic(plan, seed):
    """In-memory observations for exercising the real estimators. Never serialized."""
    rng = Random(seed)
    rows = []
    for job in plan["jobs"]:
        name = job["name"]
        fixed = name in protocol.FIXED
        for arm in job["order"]:
            local = arm in (protocol.MLX, protocol.HEAD, protocol.CACHE, protocol.Q8) or (
                arm == protocol.METAL and not fixed and name != "text-control")
            power = dict(ac=True, lowPower=0, thermal=0)
            jitter = rng.uniform(.95,1.05)
            row = dict(name=name, block=job["block"], engine=arm, input=protocol.FIXED.get(name,25),
                       count=128 if fixed else 8, limit=128, correct=None if fixed else True,
                       mode="fixed" if fixed else "natural", before=power, after=power,
                       cached=None if local else 0, cachePolicy="request-local" if local else (
                           "log" if arm==protocol.OLLAMA else "reported"), sampleCount=100,
                       startupWarmMS=200*jitter, teardownMS=5*jitter,
                       wallMS=1500*jitter, warmupMS=100*jitter, energyMJ=10*jitter,
                       cpuMJ=3*jitter, gpuMJ=5*jitter, dramMJ=2*jitter, footprintMB=100*jitter,
                       rssMB=150*jitter, p95MB=99*jitter, sampledServerMB=110*jitter)
            if fixed:
                marks = [(80+10*i)*jitter for i in range(128)]
                row.update(firstMS=marks[0], eventsMS=marks, expectedInput=row["input"],
                           mjPerToken=row["energyMJ"]/128, **protocol.stream_metrics(marks,128))
            elif name == "text-control":
                row["firstMS"] = 100*jitter
            elif name.startswith("asr-"):
                row["wordError"] = dict(refWords=8, wordEdits=0)
            rows.append(row)
    return rows


def stats(tier, repeats):
    plan = protocol.schedule(tier,protocol.coverage(tier))
    data = synthetic(plan, protocol.SEED)
    other = synthetic(plan, protocol.SEED+1)
    protocol.validate(plan, other)
    results = []
    for i in range(repeats):
        analysis, report = elapsed(protocol.analyze, plan, data)
        # Use the same group sizes with independent synthetic values for the prior.
        # This isolates the two-pass bootstrap from serialization and diagnostics.
        if i == 0:
            prior = protocol.analyze(plan, other)["samples"]
        compare, differences = elapsed(lambda: protocol.estimates(protocol.independent, {
            k:(prior[k], v, higher(k)) for k,v in report["samples"].items()}))
        results.append(dict(analysisMS=analysis, priorMS=compare,
                            comparisons=len(differences), pairs=len(report["pairs"]),
                            precision=len(report["precision"])))
    return dict(jobs=len(plan["jobs"]), rows=len(data), trials=results)



def probes():
    """Check the effective memory cadence and the process-launch cost per row."""
    from time import sleep

    with m.collect.worker(PYTHON + ["import sys;sys.stdin.read()"]) as child:
        observe = m.Conditions(False).read
        def tree():
            if m.server_tree(child.pid, False) != {child.pid}:
                raise ValueError("Mock server changed")
        def queries():
            # Same multiplicity as measurement.measure, including thermal, excluding retries.
            observe()
            observe()
            tree()
            observe()
            tree()
        def wait():
            sleep(1.27)
            return {}
        elapsed(queries)
        query_ms = [elapsed(queries)[0] for _ in range(40)]
        samples = []
        for _ in range(10):
            row = m.collect.measure(child.pid, wait, resident=True, tree={child.pid})
            samples.append([s[0] for s in row["samples"]])
        return dict(queryMS=query_ms, timestampsMS=samples)


def report(directory):
    def load(name):
        return json.loads((directory / (name+".json")).read_text())
    def paired(rows, key, arm, control):
        by_block = {(r["block"], r[arm] == control): r[key] for r in rows}
        diffs = [value-by_block[i,False] for (i, first),value in by_block.items() if first]
        if not diffs or 2*len(diffs) != len(rows):
            raise ValueError("Incomplete pairs")
        rng = Random(protocol.SEED)
        boots = [median(rng.choices(diffs, k=len(diffs))) for _ in range(4000)]
        return dict(n=len(diffs), median=median(diffs),
                    interval=[protocol.percentile(boots,q) for q in (.025,.975)])

    trial = load("probes")
    groups = {}
    for delay in (0,1,10):
        streams = [s for s in load("streams") if s["periodMS"] == delay]
        monitored = [s for s in streams if s["sampler"]]
        groups[delay] = dict(wallDeltaMS=paired(streams,"wallMS","sampler",True),
            cpuDeltaMS=paired(streams,"parentCpuMS","sampler",True),
            medianLagMS=median(median(s["receiveLagMS"]) for s in monitored),
            medianAbsoluteRateErrorPct=median(abs(s["rateErrorPct"]) for s in monitored),
            medianSamples=median(s["samples"] for s in monitored))
    tiers = {}
    for name in ("smoke","regression","release"):
        data = load(name)
        tiers[name] = dict(rows=data["rows"], **{k:protocol.describe([r[k] for r in data["trials"]])
                                                  for k in ("analysisMS","priorMS")})
    return dict(setupMS={k:protocol.describe(v) for k,v in load("setup").items()},
                queriesMS=protocol.describe(trial["queryMS"]),
                cadenceMS=protocol.describe([median(b-a for a,b in zip(t,t[1:])) for t in trial["timestampsMS"]]),
                curlMinusDirectMS={k:paired(load("transport"),k,"method","curl") for k in ("firstMS","wallMS")},
                streamsByPeriodMS=groups, statistics=tiers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New private output directory")
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    def save(name, value):
        with (args.output/(name+".json")).open("x") as f:
            json.dump(value,f,allow_nan=False,indent=2)
        print(name,"saved",flush=True)
    save("start",dict(environment=environment(), python=sys.version, os=m.output("sw_vers","-productVersion"),
                      chip=m.output("sysctl","-n","machdep.cpu.brand_string"),
                      harness=artifacts.harness_digest(m.compare.ROOT), protocol=protocol.VERSION))
    channel = m.compare.counters.Channels(b"Energy Model")
    save("setup",setup(channel))
    save("transport",transport())
    save("streams",streams(channel))
    for tier, repeats in (("smoke",10), ("regression",10), ("release",3)):
        save(tier,stats(tier,repeats))
    save("probes",probes())
    save("end",environment())
    save("costs",report(args.output))


if __name__ == "__main__":
    main()

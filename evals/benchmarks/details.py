"""Export aggregate figures from the single-pass CLI and native M5 clients."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess

from artifacts import digest
from observations import AIR


def require(ok, message):
    if not ok:
        raise ValueError(message)


def export(root):
    native = root / "measurements/native"
    extra = root / "extra"
    meta = json.loads((AIR / "observations.json").read_bytes())
    build = json.loads((native / "build.json").read_bytes())
    require(build["executable"] == meta["worker"], "Different release worker")
    require(digest(root / "full/MetalEngine-macos-arm64.tar.gz") == meta["packageSHA256"], "Different package")
    for stage in ("batch", "speech", "prefix-cow", "http", "admission", "names", "listen", "agent", "cli"):
        require((extra / (stage + ".done")).exists(), stage)

    def rows(path):
        return [json.loads(line) for line in path.read_bytes().splitlines()]

    result = dict(worker=meta["worker"], clients={k: build["binaries"][k] for k in
                  ("round10/joined/sync", "round5/matched")})
    batch = {}
    for r in rows(native / "round10/compare.jsonl"):
        lengths = ([len(seq) for seq in r["ids"]] if r["arm"] == "joined" else
                   [v["generatedCount"] for v in r["out"]])
        key = r["case"] + "-" + r["head"]
        require(lengths == ([128]*4 if r["case"] == "burst" else [64,96,128,160]), key)
        arm = batch.setdefault(key, {})
        require(r["arm"] not in arm and r["rate"] > 0, key)
        arm[r["arm"]] = round(r["rate"], 3)
    require(set(batch) == {"burst-bf", "burst-nv", "mixed-bf"} and
            all(set(v) == {"joined","ollama"} for v in batch.values()), "Incomplete batch")
    result["batchTPS"] = batch
    speech = [r for r in rows(native / "round5/b8/results.jsonl") if r["idx"]]
    result["speech"] = {}
    for arm in ("metal", "ollama"):
        rs = sorted((r for r in speech if r["arm"] == arm), key=lambda r:r["idx"])
        require([r["idx"] for r in rs] == list(range(1,13)) and all(not r["reason"] for r in rs), arm)
        result["speech"][arm] = dict(firstMS=[round(r["first"]*1000,3) for r in rs],
                                     seconds=sum(r["duration"] for r in rs), wall=sum(r["total"] for r in rs))
    queue = [r for r in rows(root / "full/http-queue.jsonl") if r["case"] == "four"]
    require(len(queue)==2 and all([x["tokens"] for x in r["rows"]]==[96]*4 for r in queue), "queue")
    result["httpFour"] = {r["arm"]: [r["burst_tok_s"], max(v["first_ms"] for v in r["rows"])] for r in queue}
    admit = [r for r in rows(extra / "http-admission.jsonl") if r["trial"] >= 0]
    require(len(admit)==2 and len({tuple(x["digest"] for x in r["rows"]) for r in admit})==1, "admission")
    result["gapMS"] = {r["arm"]: r["rows"][0]["max_ms"] for r in admit}
    with (extra / "prefix-cow.csv").open() as f:
        prefix = list(csv.DictReader(f))
    result["cacheMS"] = {}
    for name in ("resume","shared"):
        a,b = sorted((r for r in prefix if r["path"] == name), key=lambda r:int(r["mib"]))
        require(a["events_sha256"] == b["events_sha256"] and int(a["cached"])==0 < int(b["cached"]), name)
        result["cacheMS"][name] = [float(r["first_ms"]) for r in (a,b)]
    result["http"] = {}
    for arm in ("metal","ollama"):
        rs = [r for r in rows(native / "http/http.jsonl") if r["case"]!="warmup" and r["arm"]==arm]
        require(len(rs)==4 and all(r["tokens"]==128 for r in rs), arm)
        agent = [r for r in rows(native / "agent/runs.jsonl") if r["arm"]==arm]
        require(len(agent)==4 and all(r["passed"] for r in agent), arm)
        result["http"][arm] = dict(firstMS=median(r["firstMS"] for r in rs),
                                 wall=sum(r["wallMS"] for r in rs)/1000, agentSeconds=sum(r["seconds"] for r in agent))
    clips = rows(extra / "listen.jsonl")
    words = [v for r in clips for v in r["delays_ms"]]
    names = rows(extra / "names.jsonl")
    require(len(clips)==4 and len(words)==54 and all(r["correct"] for r in clips), "live")
    result["live"] = dict(draft=median(r["drafts"][0][0] for r in clips), stable=median(words),
                          final=median(r["finish_ms"] for r in clips), names=sum(r["exact"] for r in names),
                          total=len(names))
    result["cli"] = {}
    for i in range(2):
        run = json.loads((native / f"bench-{i}.json").read_bytes())
        sample, = run["samples"]
        require(sample["predictions"] == 128, "CLI output length")
        result["cli"][run["head"]] = [sample["tok_s"], sample["peak_worker_mb"]]
    # Endurance was deliberately excluded from the single pass.
    rev = "b942557a59806256f9ea1a4a624ca116a84a4680"
    result["enduranceRevision"] = rev
    result["endurance"] = []
    for name in ("unpack-nominal", "unpack"):
        data = json.loads(subprocess.check_output(["git","show",f"{rev}:evals/m5-air/{name}-endurance.json"],cwd=AIR))
        result["endurance"].append(dict(rate=data["rate"], lastTenDevice=data["finalTenMinutes"]["device"],
                                        minutes=[m["rate"] for m in data["minutes"]]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.run), indent=2))

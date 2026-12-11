"""Score one complete release replay. Never fill missing results from the historical report."""
import argparse
import csv
import json
from pathlib import Path
from statistics import harmonic_mean, mean, median
import sys

from measure import BASE, cases, run
from restore import sha
sys.path.insert(0, str(BASE))
from grade import grade
from inputs import archive
from report import pairs, percentile, rows
from score_endurance import digest, score


def require(condition, label):
    if not condition:
        raise ValueError(label)


def by_arm(data, key, arms):
    return {arm: [r for r in data if r[key] == arm] for arm in arms}


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def batch(root):
    data = read(root / "round10/compare.jsonl")
    require(len(data) == 12, "six paired bursts required")
    result = {}
    for head, name in (("nv", "burst"), ("bf", "burst"), ("bf", "mixed")):
        group = [r for r in data if (r["case"], r["head"]) == (name, head)]
        matched = pairs(group, ["block"], "arm", "joined", "ollama")
        require(len(matched) == 2, "expected two blocks per batch")
        for a, b in matched:
            require(len(a["ids"]) == len(b["out"]) == 4, name)
            for ids, out, prompt in zip(a["ids"], b["out"], cases(name)):
                require(len(ids) == out["generatedCount"] == prompt["limit"]
                        and out["promptTokens"] == len(prompt["ids"]), "unmatched token counts")
        result[name + "-" + head] = {
            g[0]["arm"]: dict(tok_s=harmonic_mean(x["rate"] for x in g),
                              peakMB=max(x["peakMB"] for x in g)) for g in zip(*matched)}
    return result


def widths(root):
    with (BASE / "sweep/partial-batch.csv").open() as f:
        ref = list(csv.DictReader(f))
    result = {}
    for width in (2, 3):
        name = "width" + str(width)
        expected, = {x["token_ids_sha256"] for x in ref
                     if x["run"] in (name, name + "b") and x["candidate"] == "1"}
        data = []
        for n in (8, 12):
            block = read(root / f"round10/{name}-{n}.jsonl")
            require([r["trial"] for r in block] == list(range(n+1)), "partial trial sequence")
            data.extend(block[1:])
        require(all([len(i) for i in r["ids"]] == [96]*width for r in data), name)
        result[name] = dict(n=len(data), tok_s=96 * width * len(data) / sum(r["total"] for r in data),
                            archivedMatches=sum(digest(r["ids"]) == expected for r in data))
    return result


def media(root):
    data = read(root / "round17/confirm.jsonl")
    ab = pairs(data, ["name", "block"], "engine", "share", "ollama")
    require(len(ab) == 12 and all(a["input"] == b["input"] for a, b in ab), "media pairs")
    result = {}
    for key in ("peakMB", "p95MB"):
        result[key] = dict(minSavingPct=min(100 * (1-a[key]/b[key]) for a, b in ab),
                           maxima=[max(r[key] for r in g) for g in zip(*ab)])
    for case in cases("media")[:-1]:
        name = case["name"]
        group = [(a, b) for a, b in ab if a["name"] == name]
        require(len(group) == 2, name)
        def correct(row):
            text = row["text"].strip()
            if name == "shapes1024":
                # Original reference response. New wording needs human review.
                return text == "There are 2 shapes; the square is blue."
            method = "number" if case["mode"] == "mixed" else "exact"
            return grade(dict(case, score=method), text)["ok"]
        result[name] = dict(firstMS=[mean(row["ttft"] for row in g) for g in zip(*group)],
                            correct=[sum(map(correct, g)) for g in zip(*group)],
                            text=[[a["text"], b["text"]] for a, b in group])
    for label, names in (("image", ["shapes1024", "screen-highlight", "earth-nasa"]),
                         ("mixed", ["mixed-amount", "spoken-jpeg"])):
        group = [(a, b) for a, b in ab if a["name"] in names]
        result[label] = {"allCorrect": all(result[n]["correct"] == [2, 2] for n in names)}
        for key in ("externalMS", "ttft"):
            result[label][key] = dict(means=[mean(r[key] for r in g) for g in zip(*group)],
                                      pooledRatio=sum(b[key] for a, b in group)/sum(a[key] for a, b in group),
                                      minimumRatio=min(b[key]/a[key] for a, b in group))
    return result


def http(root):
    data = [dict(r, order=r["block"]//2) for r in read(root / "http/http.jsonl") if r["case"] != "warmup"]
    ab = pairs(data, ["order", "case"], "arm", "metal", "ollama")
    require(len(ab) == 8 and all(a["prompt"] == b["prompt"] and a["tokens"] == b["tokens"] == 128
                                for a, b in ab), "unmatched HTTP")
    result = {g[0]["arm"]: dict(tok_s=1024000/sum(r["wallMS"] for r in g),
                                firstMS=median(r["firstMS"] for r in g)) for g in zip(*ab)}
    result["sameText"] = sum(a["answer"] == b["answer"] for a, b in ab)
    result["faster"] = sum(a["wallMS"] < b["wallMS"] for a, b in ab)
    return result


def speech(root):
    data = [r for i in (8, 9) for r in read(root / f"round5/b{i}/results.jsonl") if r["idx"] != 0]
    ab = pairs(data, ["block", "idx"], "arm", "metal", "ollama")
    require(len(ab) == 24, "incomplete follow-up")
    valid = [(a, b) for a, b in ab if not a["reason"] and not b["reason"]]
    result = {"valid": len(valid), "earlier": sum(a["first"] < b["first"] for a, b in valid)}
    for g in zip(*valid):
        times = [1000*r["first"] for r in g]
        result[g[0]["arm"]] = dict(firstMS=median(times), p95MS=percentile(times),
                                   realTime=sum(r["duration"] for r in g)/sum(r["total"] for r in g))
    return result


def recording_matches(root, history):
    # Compare the complete wave files. Skip the prompt at index zero in both blocks.
    with archive(history, "history.zip") as z:
        return {arm:sum(z.read(f"metal-engine-round5/b{i}/{arm}-{idx:02d}.wav") ==
                        (root / f"round5/b{i}/{arm}-{idx:02d}.wav").read_bytes()
                        for i in (8,9) for idx in range(1,13)) for arm in ("metal", "ollama")}


def decode(root):
    data = [r for r in read(root / "round23/check.jsonl") if r["round"] >= 0]
    ab = pairs(data, ["name", "round"], "mode", "serial", "both")
    reference = {(r["name"], r["round"], r["mode"]): r["digest"] for r in rows("decode")}
    require(len(ab) == 24 and all(len(x["generated"]) == 128 for x in data), "decode pairs")
    result = dict(sameIDs=sum(a["generated"] == b["generated"] for a, b in ab))
    for g in zip(*ab):
        result[g[0]["mode"]] = dict(tok_s=3072/sum(r["time"] for r in g),
            p95ms=percentile(round((b-a)*1e6) for r in g for a,b in zip(r["gaps"], r["gaps"][1:]))/1000,
            archivedMatches=sum(digest(x["generated"]) == reference[x["name"], x["round"], x["mode"]] for x in g))
    return result


def cli(root):
    data = [json.loads((root / f"bench-{i}.json").read_bytes()) for i in range(4)]
    result = {}
    for head, group in by_arm(data, "head", ("nvfp4", "bf16")).items():
        turns = [s for block in group for s in block["samples"]]
        require(len(turns) == 10 and all(t["cached"] == 0 and t["streamed"] == 128 for t in turns), head)
        result[head] = dict(tok_s=harmonic_mean(t["tok_s"] for t in turns),
                            peakMB=max(t["peak_worker_mb"] for t in turns),
                            matches=sum(t["matches_warmup"] for t in turns))
    return result


def concurrent(root):
    data = read(root / "round10/media.jsonl")
    require(len(data) == 22, "concurrent controls")
    ab = pairs([r for r in data if r["arm"] != "ollama"], ["block", "case"], "arm", "native", "serial")
    require(len(ab) == 8, "serial control")
    result = dict(sameIDs=sum(a["generated"] == b["generated"] for a, b in ab),
                  maxActive={case:[r["maxActive"] for r,_ in ab if r["case"] == case]
                             for case in ("two","four","reordered","video")})
    for arm, g in by_arm([r for r in data if r["case"] == "reordered"], "arm", ("native", "ollama")).items():
        require(len(g) == 2 and all(len(r["inputLengths"]) == 4 for r in g), arm)
        result[arm] = dict(wall=mean(r["wall"] for r in g), counts=[r["count"] for r in g])
    return result


def agent(root):
    result = {}
    for arm, g in by_arm(read(root / "agent/runs.jsonl"), "arm", ("metal", "ollama")).items():
        require(len(g) == 8 and len({(r["block"], r["task"]) for r in g}) == 8, arm)
        result[arm] = dict(passed=sum(r["passed"] for r in g), seconds=sum(r["seconds"] for r in g))
    return result


def quality(root):
    result = {}
    checkpoint = run.tokenizer()
    for arm in ("native", "ollama"):
        lines = (root / f"metal-engine-eval-expansion/{arm}.jsonl").read_bytes().splitlines()
        if arm == "ollama" and lines[0].startswith(b"Ollama "):
            lines = lines[1:]
        data = list(map(json.loads, lines))
        expected = cases("quality")
        require(len(data) == sum(c["repeats"] for c in expected), "quality row count")
        failures = []
        for case in expected:
            group = [r for r in data if r["name"] == case["name"]]
            require([r["trial"] for r in group] == list(range(case["repeats"])), case["name"])
            answers = [r["text"] if "text" in r else run.decode(r["generated"], checkpoint) for r in group]
            passed = sum(grade(case, a)["ok"] for a in answers)
            if passed != len(group):
                failures.append(case["name"])
            if case["name"] == "asr-negation":
                speech_sample = dict(passed=passed, completionMS=median(r["completion"] for r in group))
        result[arm] = dict(passed=len(expected)-len(failures), failed=failures, negation=speech_sample)
    return result


def long(root):
    data = read(root / "prepared.jsonl")
    tests = {r["name"]:r for r in run.fixtures()}
    ref = {r["name"]:r["generated"] for r in rows("prepared")}
    require(len(data) == 7 and {r["name"] for r in data} == tests.keys(), "context replay")
    require(all(r["preparedDecode"] for r in data), "prepared decode disabled")
    checkpoint = run.tokenizer()
    return {r["name"]: dict(passed=run.passes(tests[r["name"]], run.decode(r["generated"], checkpoint)),
                        sameIDs=ref[r["name"]] == r["generated"], tokens=len(r["generated"]),
                        tok_s=r["decodeRate"] if len(r["generated"]) >= 96 else None) for r in data}


def endurance(path):
    e = score(path / "soak.jsonl", path / "counters.jsonl")
    result = {k:e[k] for k in ("n", "rate", "wallRate", "p95ms", "matchingReplies", "replyRates", "peakMB")}
    result.update(lastTen=e["finalTenMinutes"]["rate"], lastTenP95ms=e["finalTenMinutes"]["p95ms"],
                  lastTenDevice=e["finalTenMinutes"].get("device"), minutes=[m["rate"] for m in e["minutes"]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("soak", type=Path)
    parser.add_argument("--history", type=Path, help="Compare recordings to the original history.zip")
    args = parser.parse_args()
    manifest = args.workspace / "manifest.json"
    if manifest.exists():
        require(args.soak.resolve() == args.workspace.resolve(), "score the preserved directory as one unit")
        for path, expected in json.loads(manifest.read_bytes()).items():
            target = (args.workspace / path).resolve()
            require(target.is_relative_to(args.workspace.resolve()) and sha(target) == expected, path)
    out = {fn.__name__:fn(args.workspace) for fn in
           (batch, widths, media, http, speech, decode, cli, concurrent, agent, quality, long)}
    out["endurance"] = endurance(args.soak)
    if args.history:
        out["speech"]["identicalWAVs"] = recording_matches(args.workspace, args.history)
    out["buildSHA256"] = sha(args.workspace / "build.json")
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))

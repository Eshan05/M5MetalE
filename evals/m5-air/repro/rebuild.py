"""Regenerate archived M5 tables and compare them with the release, offline."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import sys
import wave
from collections import defaultdict
from pathlib import Path

import plot
from grade import grade
from inputs import HERE, ROOT, archive, cases, read, resolve

REFERENCE = HERE.parent
sys.path[:0] = [str(REFERENCE), str(ROOT / "evals/long-context")]
import report
import run
import score_endurance
import legacy

REPORT_HASHES = read(HERE / "report-sha256.json")


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def digest(ids):
    return hashlib.sha256(compact(ids).encode()).hexdigest()


def check(actual, expected, name):
    if actual != expected:
        raise ValueError(f"Archive mismatch for {name}")


def verify_extract(path):
    # Keep live regression inputs under direct comparison. Retired extracts
    # and charts are pinned to the output of the original archive replay.
    if path.name in REPORT_HASHES:
        check(hashlib.sha256(path.read_bytes()).hexdigest(), REPORT_HASHES[path.name], path.name)
    else:
        check(path.read_bytes(), (REFERENCE / path.name).read_bytes(), path.name)
    print("Verified", path.name)


def project(out, rows, name, fields=None):
    path = out / (name + ".jsonl")
    with path.open("x") as stream:
        for row in rows:
            if fields:
                row = {k: row.get(k) for k in fields.split()}
            print(compact(row), file=stream)
    verify_extract(path)


def partial(out, raw):
    path = Path("sweep/partial-batch.csv")
    (out / path.parent).mkdir()
    with (out / path).open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("run pair candidate tokens elapsed_s device_gpu_mj thermal finish_s token_ids_sha256".split())
        for name in ("burst", "mixed", "partial", "partialQ", "width3", "width3b", "width2", "width2b"):
            for row in raw(f"batch/{name}.jsonl"):
                if row["trial"] >= 0:
                    writer.writerow([name, row["trial"], row["mode"], sum(map(len, row["ids"])),
                                     row["total"], row.get("deliveredGPUmJ", ""), row["thermal"],
                                     " ".join(str(t[-1]) for t in row["timestamps"]), digest(row["ids"])])
    check((out / path).read_bytes(), (REFERENCE / path).read_bytes(), path)
    print("Verified", path)


def endurance(out, raw, z):
    case, = (c for c in run.fixtures() if c["name"] == "fiction-analysis")
    for arm, engine in (("soak", "metal"), ("oll", "ollama")):
        data = legacy.compare(arm, raw(arm + ".jsonl"), raw, case, run)
        check(json.loads(compact(data)), raw(engine + "-stats.json"), engine + " legacy stats")
        summary = {k: v for k, v in data.items() if not isinstance(v, list)}
        summary["minutes"] = [{k: m[k] for k in ("start", "end", "rate", "n", "p95ms")}
                              for m in data["intervals"]]
        name = engine + "-endurance.json"
        (out / name).write_text(json.dumps(summary, indent=2) + "\n")
        verify_extract(out / name)
    for arm in ("prepared", "fused", "four", "four-retry", "unpack", "unpack-nominal"):
        log = out / arm
        log.mkdir()
        for filename in ("tokens.jsonl", "counters.jsonl"):
            (log / filename).write_bytes(z.read(f"{arm}/{filename}"))
        scored = score_endurance.score(log / "tokens.jsonl", log / "counters.jsonl")
        name = arm + "-endurance.json"
        (out / name).write_text(json.dumps(scored, indent=2) + "\n")
        verify_extract(out / name)
    for arm in ("fused", "four"):
        plot.draw(out, arm)
        name = arm + "-endurance.svg"
        verify_extract(out / name)


def quality(raw):
    catalog = {c["name"]: c for c in cases("quality")}
    checkpoint = run.tokenizer()
    grouped = defaultdict(list)
    for engine in ("native", "ollama"):
        for row in raw(engine + ".jsonl"):
            if row.get("status") == "error":
                outcome = dict(ok=False, answer=row["error"])
            else:
                answer = row.get("text")
                if answer is None:
                    answer = run.decode(row["generated"], checkpoint)
                outcome = dict(answer=answer, **grade(catalog[row["name"]], answer))
            grouped[row["name"], engine].append({**row, **outcome, "engine": engine})
    rows = [row for group in grouped.values() for row in group]
    check(rows, raw("quality.jsonl"), "quality regrade")
    return rows


def regenerate(z, out):
    def raw(name):
        if name.endswith(".jsonl"):
            lines = z.read(name).splitlines()
            if name == "ollama.jsonl" and lines[0].startswith(b"Ollama "):
                lines = lines[1:]  # Server version banner in the original stdout capture.
            return [json.loads(line) for line in lines]
        return json.loads(z.read(name))

    project(out, [raw(f"cli/{i}.json") for i in range(1, 5)], "cli")
    project(out, raw("prepared.jsonl"), "prepared")
    project(out, raw("media.jsonl"), "media",
            "name engine block order input text ttft externalMS peakMB p95MB beforeThermal afterThermal")
    project(out, raw("batch.jsonl"), "batch", "head case arm block total rate peakMB p95")
    project(out, raw("concurrent.jsonl"), "concurrent", "arm case block wall count peakMB maxActive")
    project(out, raw("agent.jsonl"), "agent", "task block arm seconds passed tools")
    http = raw("http.jsonl")
    for row in http:
        row["answerSHA256"] = hashlib.sha256(row.pop("answer").encode()).hexdigest()
    project(out, http, "http", "block arm case firstMS wallMS prompt tokens reason answerSHA256")
    speech = (r for b in range(10) for r in raw(f"speech/{b}.jsonl") if r["idx"] > 0)
    project(out, speech, "speech", "block idx arm first total duration reason")
    graded = quality(raw)
    for row in graded:
        row.setdefault("input", row.get("promptTokens"))
    project(out, graded, "quality", "name trial engine ok answer input ttft completion peakMB")
    decode = [r for r in raw("decode.jsonl") if r["round"] >= 0]
    for r in decode:
        r["digest"] = digest(r["generated"])
        r["tokens"] = len(r["generated"])
        r["gapsUS"] = [round((b-a)*1e6) for a,b in zip(r["gaps"], r["gaps"][1:])]
    project(out, decode, "decode", "name round mode tokens time gpu peak thermal digest gapsUS")
    partial(out, raw)
    endurance(out, raw, z)


def render(directory):
    report.HERE = directory
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report.text()
        report.http()
        report.media()
        report.parallel()
        report.partial_batch()
        report.speech()
    return buf.getvalue()


def verify_recordings(z, path):
    count = 0
    with archive(path, "history.zip") as history:
        for block in range(10):
            for row in map(json.loads, z.read(f"speech/{block}.jsonl").splitlines()):
                name = "metal-engine-round5/" + row["filename"]
                with wave.open(io.BytesIO(history.read(name))) as recording:
                    check(recording.getparams()[:4], (1, 2, 24000, row["pcm"]), name)
                    check(len(recording.readframes(row["pcm"])), row["pcm"] * 2, name)
                count += 1
    check(count, 260, "speech recording count")
    print("Verified", count, "speech recordings including warm-ups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path, help="Also verify the archived speech WAVs")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions are required by the historical scorers")
    run.checkpoint_tokenizer_path()
    with archive(args.runs) as z:
        if args.history:
            verify_recordings(z, args.history)
        args.output.mkdir()
        fixtures = args.output / "fixtures"
        fixtures.mkdir()
        resolve([r for suite in ("media","quality","four","video") for r in cases(suite)],
                args.runs, fixtures)
        regenerate(z, args.output)
    output = render(args.output)
    (args.output / "report.txt").write_text(output)
    verify_extract(args.output / "report.txt")
    print("All tables match", args.output / "report.txt")


if __name__ == "__main__":
    main()

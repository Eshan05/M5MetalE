"""Supplementary audiovisual trials. Keep the v4 silent-video baseline intact."""
import json
import math
from pathlib import Path
import re
import shutil
import subprocess

from artifacts import digest
from bench_protocol import METAL, MLX, analyze, fingerprint, schedule, validate

GENERATOR = Path(__file__).resolve().parents[1] / "multimodal/video.swift"
SPOKEN = "Answer the final spoken question using the video. Give only the answer."
CUE = "What color is the background while the person speaks? Answer with only the color."
CASES = {
    "av-transcript": dict(video="full.mp4", prompt="Transcribe the speech exactly.", limit=30,
                          score="wer", expect="The quick brown fox jumps over the lazy dog."),
    "av-typed": dict(video="full.mp4", limit=30, expect="Blue",
                     prompt="What color is the background at the end of this video? Answer with only the color."),
    "av-spoken": dict(video="full.mp4", wave="end.wav", prompt=SPOKEN, limit=24, expect="Blue"),
    "av-muted": dict(video="full.mp4", wave="end.wav", prompt=SPOKEN, soundtrack=False, limit=24, expect="Blue"),
    "av-order-hd": dict(video="hevc.mp4", limit=24, score="wer", expect="Red Blue",
                         prompt="What colors appear in the background, in order? Give just the two colors separated by a comma."),
    "av-early": dict(video="early.mp4", prompt=CUE, limit=24, expect="Red"),
    "av-late": dict(video="late.mp4", prompt=CUE, limit=24, expect="Blue"),
}
FILES = {t[k] for t in CASES.values() for k in ("video", "wave") if k in t}


def panel_plan(tier):
    plan = schedule(tier, dict.fromkeys(CASES, "video"))
    for job in plan["jobs"]:
        # Our MLX adapter can take frames and a WAV but ignores embedded sound.
        if CASES[job["name"]].get("soundtrack", True):
            job["order"] = [METAL]
    return plan


def check_route(row):
    case = CASES[row["name"]]
    if row["limit"] != case["limit"] or "firstMS" in row:
        raise ValueError("Unexpected video output budget or streaming measurement")
    if row["engine"] == MLX:
        if case.get("soundtrack", True):
            raise ValueError("Unmatched embedded soundtrack")
        return
    info = row["videoInfo"]
    if set(info) != {"hardwareDecoded", "height", "width", "timestamps", "soundtrackTokens", "questionTokens"}:
        raise ValueError("Unexpected video metadata")
    length = 20 if case["prompt"] == CUE else 4
    stamps, counts = info["timestamps"], info["soundtrackTokens"]
    if (type(info["questionTokens"]) is not int or info["questionTokens"] < 0
            or info["hardwareDecoded"] is not True or len(stamps) != length or len(counts) != length
            or not all(math.isfinite(t) and 0 <= t < length for t in stamps)
            or any(a >= b for a,b in zip(stamps, stamps[1:]))
            or not all(type(n) is int and n >= 0 for n in counts)
            or (sum(counts) > 0) != case.get("soundtrack", True)
            or (info["questionTokens"] > 0) != ("wave" in case)):
        raise ValueError("Unexpected native video or audio routing")


def prepare(out, baseline, prior):
    """Reuse only locally retained fixtures bound to the supplied snapshot."""
    import compare
    root = out / "video-fixtures"
    old = prior["extra"].get("nativeVideo") if prior else None
    if old and old["cases"] != fingerprint(CASES):
        raise ValueError("Native video case definitions changed")
    if old and (baseline.parent / root.name).is_dir():
        root.mkdir()
        for f in sorted(FILES):
            shutil.copyfile(baseline.parent / root.name / f, root / f)
            if digest(root / f) != old["files"][f]:
                raise ValueError("Baseline video fixture digest changed: " + f)
    else:
        compare.resolve([dict(video="red-blue.mp4", wave="fox396.wav")], None, out)
        subprocess.run(["swift", GENERATOR, root, "--fixtures-only"], check=True)
    return {f: digest(root / f) for f in FILES}


def measure_panel(tier, files, out, conditions, channel):
    from measurement import measure
    root = out / "video-fixtures"
    plan = panel_plan(tier)
    rows = []
    with (out / "private.jsonl").open("a") as raw:
        for job in plan["jobs"]:
            name = job["name"]
            task = dict(CASES[name], name=name, _videoProbe=True)
            for field in ("video", "wave"):
                if field in task:
                    task[field] = str(root / task[field])
            block = []
            for engine in job["order"]:
                row = measure(engine, task, out, f"av-{len(rows)}", conditions, channel, None)
                row.update(name=name, engine=engine, block=job["block"])
                check_route(row)
                print(json.dumps(row, allow_nan=False), file=raw, flush=True)
                row.pop("text")
                rows.append(row)
                block.append(row)
            validate(dict(tier=tier, jobs=[job]), block)
    if files != {f: digest(root / f) for f in FILES}:
        raise ValueError("Video inputs changed during measurement")
    return dict(cases=fingerprint(CASES), files=files, trials=rows)


def include(result, panel, tier):
    if (panel["cases"] != fingerprint(CASES) or panel["files"].keys() != FILES
            or not all(re.fullmatch("[a-f0-9]{64}", h) for h in panel["files"].values())):
        raise ValueError("Missing or changed audiovisual fixtures")
    rows = panel["trials"]
    data = analyze(panel_plan(tier), rows)
    for row in rows:
        check_route(row)
    for key in ("metrics", "checks", "samples", "pairs"):
        result[key].update(data[key])


def same_inputs(name, prior, current):
    return all(prior["files"][task] == current["files"][task]
               for key, task in CASES[name].items() if key in ("video", "wave"))


def report(snapshot):
    lines = ["", "### Native video with audio", "",
             "Median complete reply time, peak worker footprint and device energy include missed answers. "
             "The MLX-VLM adapter reads frames and a separate WAV only. The Ollama and llama.cpp "
             "adapters do not supply a matching movie input. Unmatched cases have no speedup claim. "
             "Cross-build timing comparisons require identical media hashes.", "",
             "| Task | Engine | Correct | Reply | Peak worker | Energy |",
             "|---|---|---:|---:|---:|---:|"]
    for name in CASES:
        for engine in (METAL, MLX):
            k = f"{name}/{engine}"
            if k in snapshot["checks"]:
                c = snapshot["checks"][k]
                wall, peak, energy = (snapshot["metrics"][f"{k}/{m}"]["median"]
                                      for m in ("wallMS", "footprintMB", "energyMJ"))
                lines.append(f"| {name} | {engine} | {c['passed']}/{c['total']} | "
                             f"{wall:.1f} ms | {peak:.1f} MB | {energy:.1f} mJ |")
    return lines

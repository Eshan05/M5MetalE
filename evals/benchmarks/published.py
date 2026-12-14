"""Offline links between public claims, archived data and the current sources."""
import csv
import hashlib
from statistics import mean, median
import json
import re
from pathlib import Path
from results import AIR, RELEASE, http_admission, http_queue, live, lines, published

ROOT = AIR.parents[1]


def check_claims(readme):
    ref = published()

    # Compare within each row so an unrelated occurrence cannot mask stale text.
    rows = {
        "Peak CLI worker": ("metal.cli.nvfp4.peakMB", "metal.cli.bf16.peakMB", ",.0f"),
        "Warm CLI, 10": ("metal.cli.nvfp4.tok_s", "metal.cli.bf16.tok_s", ".1f"),
        "Cached 32K decode": ("metal.decode.both.tok_s", "metal.decode.serial.tok_s", ".1f"),
        "Four 128-token replies, NVFP4": ("metal.burst-nv.tok_s", "ollama.burst-nv.tok_s", ".1f"),
        "Four 128-token replies, BF16": ("metal.burst-bf.tok_s", "ollama.burst-bf.tok_s", ".1f"),
        "Four replies of 64": ("metal.mixed-bf.tok_s", "ollama.mixed-bf.tok_s", ".1f"),
        "Eight OpenCode": ("metal.agent.seconds", "ollama.agent.seconds", ".2f"),
        "Median time to first visible": ("metal.http.firstMS", "ollama.http.firstMS", ".1f"),
        "Delivered throughput": ("metal.http.tok_s", "ollama.http.tok_s", ".1f"),
        "Three image questions": ("metal.image.externalMS", "ollama.image.externalMS", ",.0f"),
        "Spoken question over": ("metal.mixed.externalMS", "ollama.mixed.externalMS", ",.0f"),
        "Largest process peak": ("metal.media.peakMB", "ollama.media.peakMB", ",.0f"),
        "Largest within-request": ("metal.media.p95MB", "ollama.media.p95MB", ",.0f"),
        "Whole-file transcription": ("metal.asr.ms", "ollama.asr.ms", ".0f"),
        "Four overlapping": ("metal.overlapping.wall_s", "ollama.overlapping.wall_s", ".2f"),
        "Median time to first audio": ("metal.speech.firstMS", "ollama.speech.firstMS", ".0f"),
        "p95 time to first audio": ("metal.speech.p95MS", "ollama.speech.p95MS", ".0f"),
        "Audio generated per": ("metal.speech.realTime", "ollama.speech.realTime", ".2f"),
        "Text decode, 29": ("MetalEngine.text.decodeTPS", "MLX-VLM.text.decodeTPS", ".1f"),
        "Text decode, 32": ("MetalEngine.long.decodeTPS", "MLX-VLM.long.decodeTPS", ".1f"),
        "Code review, 2,049": ("MetalEngine.text.review_s", "MLX-VLM.text.review_s", ".2f"),
    }
    for key, (a, b, fmt) in rows.items():
        row, = [line for line in readme.splitlines() if line.startswith("| " + key)]
        for cell, metric in zip(row.split("|")[2:4], (a,b), strict=True):
            if not re.search(r"(?<![0-9.])" + re.escape(format(ref[metric], fmt)) + r"(?![0-9.])", cell):
                raise ValueError(f"README mismatch on {metric}, expected {ref[metric]:{fmt}}")
    def cells(label, *expected):
        row, = [line for line in readme.splitlines() if line.startswith("| " + label)]
        actual = [x.strip().replace("**", "") for x in row.split("|")[2:-1]]
        if actual != list(expected):
            raise ValueError(f"README mismatch on {label}, expected {expected}")

    def headline(prefix, name, unit, divisor, digits, difference):
        a, b = [ref[engine + "." + name] for engine in ("metal", "ollama")]
        cells("[" + prefix, *(f"{x/divisor:.{digits}f} {unit}" for x in (a,b)), difference(a,b))

    faster = lambda a,b: f"{b/a:.2f}× faster"
    lower = lambda a,b: f"{1-a/b:.0%} lower"
    higher = lambda a,b: f"{a/b-1:.0%} higher"
    headline("Image →", "image.externalMS", "s", 1000, 2, faster)
    headline("Spoken question", "mixed.externalMS", "s", 1000, 2, faster)
    headline("Largest media", "media.peakMB", "GB", 1000, 2, lower)
    headline("Streaming text", "http.tok_s", "tok/s", 1, 1, higher)
    headline("Four concurrent", "burst-nv.tok_s", "tok/s", 1, 1, higher)
    headline("Time to first", "speech.firstMS", "ms", 1, 0, lower)
    cells("Total time for 1,024", *(f"{1024/ref[e+'.http.tok_s']:.2f} s" for e in ("metal", "ollama")))
    for label, field, unit, digits, divisor, difference in (
            ("Text decode, 29", "text.decodeTPS", "tok/s", 1, 1, lambda a,b:f"{a/b-1:.1%} higher"),
            ("Text decode, 32", "long.decodeTPS", "tok/s", 1, 1, lambda a,b:f"{a/b-1:.1%} higher"),
            ("Code review, 2,049", "text.review_s", "s", 2, 1, lambda a,b:f"{1-a/b:.1%} less time"),
            ("Median time to first token", "publicStream32K.first_median_s", "s", 2, 1, lambda a,b:f"{1-a/b:.1%} less time"),
            ("Mean time to complete response", "publicStream32K.wall_mean_s", "s", 2, 1, lambda a,b:f"{1-a/b:.1%} less time"),
            ("Peak worker memory", "publicStream32K.peak_MB", "GB", 2, 1000, lambda a,b:f"{1-a/b:.1%} lower")):
        a,b = (ref[e + "." + field] for e in ("MetalEngine", "MLX-VLM"))
        cells(label, *(f"{x/divisor:.{digits}f} {unit}" for x in (a,b)), difference(a,b))

    old = live([r for r in lines(AIR.parent / "multimodal/listen-latency.jsonl") if r["binary"] == "baseline"])
    for label, field, fmt in (("First draft", "firstDraftMS", lambda x:f"{x/1000:.2f} s"),
                              ("Word end", "stableMS", lambda x:f"{x:.0f} ms"),
                              ("Last audio", "finishMS", lambda x:f"{x:.0f} ms")):
        cells(label, fmt(old["live." + field]), fmt(ref["live." + field]))

    run = json.loads(RELEASE.read_bytes())["endurance"]
    history = [json.loads((AIR / f"{name}-endurance.json").read_bytes()) for name in ("unpack-nominal","unpack")]
    devices = [run["lastTenDevice"]] + [s["finalTenMinutes"]["device"] for s in history]
    minutes = [run["minutes"]] + [[m["rate"] for m in s["minutes"]] for s in history]
    cells("Four-row decoding", *(f"{d['gpuW']:.2f} W" for d in devices))
    cells("Throughput over", *(f"{s['rate']:.2f} tok/s" for s in [run, *history]))
    cells("First → last", *(f"{m[0]:.2f} → {m[-1]:.2f}" for m in minutes))
    cells("GPU energy", *(f"{d['gpuMillijoulesPerToken']:.2f} mJ" for d in devices))
    for label, current, key, unit in (("Final ten", "lastTen", "rate", "tok/s"),
                                      ("p95 token gap", "lastTenP95ms", "p95ms", "ms")):
        values = [run[current]] + [s["finalTenMinutes"][key] for s in history]
        cells(label, *(f"{x:.2f} {unit}" for x in values))

    def sentence(prefix, *values):
        line, = [s for s in readme.splitlines() if s.startswith(prefix)]
        if not all(value in line.replace("**", "") for value in values):
            raise ValueError(f"README mismatch on {prefix}, expected {values}")

    second = AIR / "second-pass"
    http = {}
    packaged = lines(second / "http/packaged.jsonl")
    http_queue(packaged, http, {})
    if any(row["tokens"] != 96 for r in packaged if r["case"] == "four" for row in r["rows"]):
        raise ValueError("Expected 96 generated tokens per HTTP client")
    http_admission(lines(second / "http/admission.jsonl"), http)
    sentence("| [Continuous HTTP batching", "96 tokens each", f"{http['http.continuous.four.burstTPS']:.0f} tok/s combined")
    sentence("`./metal serve` batches", f"{http['http.continuous.four.lastFirstMS']:,.0f} ms",
             f"{http['http.serial.four.lastFirstMS']:,.0f} ms")
    whole, adaptive = (http[f"http.admission.{arm}.maxGapMS"] for arm in ("whole", "adaptive"))
    sentence("| [Adaptive admission", f"{1-adaptive/whole:.1%} shorter", f"{whole:,.0f} → {adaptive:,.0f} ms")
    with (second / "features/integrated/features.csv").open() as f:
        trials = [row for row in csv.DictReader(f) if int(row["round"]) >= 0]
    cases = {r["case"] for r in trials}
    def first_ms(case, arm):
        times = [float(r["first_ms"]) for r in trials if r["case"] == case and r["arm"] == arm]
        if len(times) != 6:
            raise ValueError(f"Incomplete visual timings for {case} {arm}")
        return median(times)
    if len(cases) != 8:
        raise ValueError("Expected eight visual workloads")
    savings = [1-first_ms(case, "repeat")/first_ms(case, "off") for case in cases]
    sentence("| [Visual caching", f"{min(savings)*100:.0f}–{max(savings):.0%} lower")

    sentence("On a **", *(f"{ref[key]:.1f} tokens/s" for key in
                          ("metal.cli.nvfp4.tok_s", "metal.burst-nv.tok_s", "metal.32k.sustained.rate")))
    sentence("The M5 averaged", f"{run['rate']:.2f} tok/s", f"All {run['matchingReplies']} replies")
    sentence("MetalEngine used **at least", f"{ref['metal.media.peakMB.minSavingPct']:.1f}% less peak",
             f"{ref['metal.media.p95MB.minSavingPct']:.1f}% less p95")
    if not ref["paired.publicStream32K.first_wins"] == ref["paired.publicStream32K.wall_wins"] == 6:
        raise ValueError("Expected six paired streaming wins")
    sentence("MetalEngine delivered the first token", "6 of 6",
             f"{ref['paired.publicStream32K.mean_saved_s']:.2f} seconds",
             f"{1-ref['MetalEngine.publicStream32K.peak_MB']/ref['MLX-VLM.publicStream32K.peak_MB']:.1%}")
    for path, label in (("resume","Resume a conversation"), ("shared","Reuse a shared system prompt")):
        off, on = (ref[f"prefix.cow.{path}.{budget}.first_ms"] for budget in (0,64))
        cells(label, f"{off/1000:.2f} s", f"{on:.0f} ms", f"{off/on:.0f}×")
        if path == "resume":
            sentence("[Resuming a cached", f"{on:.0f} ms", f"{off/on:.0f}×")
    sentence("Across four clips", *(f"{1-ref[k]/old[k]:.1%} sooner" for k in ("live.stableMS", "live.finishMS")))
    sentence("MetalEngine streamed the first", f"{ref['metal.speech.earlier']} of 24",
             f"{1-ref['metal.speech.p95MS']/ref['ollama.speech.p95MS']:.1%}",
             f"{ref['metal.speech.realTime']/ref['ollama.speech.realTime']-1:.1%}")
    sentence("![Four concurrent", *(f"{ref[e+'.burst-'+h+'.tok_s']:.1f}" for e in ("metal","ollama") for h in ("nv","bf")))
    sentence("![Three 15-minute", *(f"{s['rate']:.2f}" for s in [run, *history]))
    for kind, label in (("text", "Per output token"), ("image", "Per image answer"),
                        ("mixed", "Per spoken question with an image")):
        cells(label, *(f"{1-ref[f'MetalEngine.{kind}.mJ']/ref[f'{e}.{kind}.mJ']:.1%}"
                       for e in ("Ollama", "MLX-VLM")))
    sentence("![Estimated GPU", *(f"{ref[e+'.'+kind+'.mJ']/divisor:.2f}"
             for kind,divisor in (("text",1),("image",1000),("mixed",1000)) for e in ("MetalEngine","MLX-VLM","Ollama")))


def check_performance_notes(notes):
    with (AIR / "mlx-vlm-text.csv").open() as f:
        samples = list(csv.DictReader(f))
    for label, lengths, n in (("Code and explanation", {29,34}, 8), ("Code review, 2,049", {2049}, 4),
                              ("Code review, 32,585", {32585}, 2)):
        row, = [s for s in notes.splitlines() if s.startswith("| " + label)]
        values = []
        for engine in ("MetalEngine", "MLX-VLM"):
            arm = [r for r in samples if int(r["input_tokens"]) in lengths and r["engine"] == engine]
            if len(arm) != n or any(int(r["output_tokens"]) != 128 for r in arm):
                raise ValueError(f"Incorrect sample count for {engine} {label}")
            first = median(float(r["first_ms"]) for r in arm)
            values.append((f"{127*n/sum(float(r['decode_s']) for r in arm):.1f}",
                           f"{first:.0f}" if n != 2 else f"{first/1000:.2f}",
                           f"{mean(float(r['wall_s']) for r in arm):.2f}"))
        expected = [str(n)] + [" / ".join(pair) + unit for pair, unit in
                               zip(zip(*values), (" tok/s", " ms" if n != 2 else " s", " s"))]
        if [s.strip() for s in row.split("|")[2:-1]] != expected:
            raise ValueError(f"Performance notes mismatch on {label}, expected {expected}")


def check():
    check_claims((ROOT / "README.md").read_text())
    check_performance_notes((ROOT / "docs/PERFORMANCE.md").read_text())
    old = set(json.loads((RELEASE.parent / "build.json").read_bytes())["sources"].values())
    sources = [p for p in (ROOT / "Sources").rglob("*") if p.is_file()]
    changed = sum(hashlib.sha256(p.read_bytes()).hexdigest() not in old for p in sources)
    print(f"README performance tables match archived data. {changed}/{len(sources)} current source files "
          "have no identical digest in the published release build.")
    if changed:
        print("::notice::Archived numbers are historical. Run the full M5 comparison before refreshing claims.")


if __name__ == "__main__":
    check()

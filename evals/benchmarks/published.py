"""Offline links between public claims, archived data and the current sources."""
import argparse
import csv
import artifacts
from statistics import mean, median
import json
from observations import (AIR, EXCERPTS, GROUPS, advantage_table, llama_memory, load, load_llama,
                          load_q8, panel, q8_table, paired_table, table)

ROOT = AIR.parents[1]


def check_claims(readme):
    rows, q8, llama = load(), load_q8(), load_llama()
    memory = llama_memory()
    llama_results = paired_table(llama, {"MetalEngine": "MetalEngine", "llama.cpp": "llama.cpp"}, memory)
    for rendered in (advantage_table(rows, q8, llama), table(rows), q8_table(q8), llama_results, panel(rows)):
        if readme.count(rendered) != 1:
            raise ValueError("README table differs from the recorded observations")
    for label, peaks in memory.items():
        reduction = f"{1-peaks['MetalEngine'][1]/peaks['llama.cpp'][1]:.0%}"
        claim = "less resident memory at 32K" if label == "32K review" else "less on media"
        if f"{reduction} {claim}" not in readme:
            raise ValueError("Resident memory summary differs from the recorded measurements")
    for n in EXCERPTS:
        key = f"review-{n}"
        if not all(rows["MetalEngine"][key]["decodeTPS"] > rows[e][key]["decodeTPS"]
                   for e in ("Ollama", "MLX-VLM")):
            raise ValueError(f"Check decode headline at {n}")
        if llama["MetalEngine"][key]["decodeTPS"] <= llama["llama.cpp"][key]["decodeTPS"]:
            raise ValueError(f"Check paired llama.cpp decode claim at {n}")
    for label in ("Archived single-pass comparisons", "separate precision run",
                  "benchmark workers differ from the v0.1.0 download", "evals/benchmarks/PROTOCOL.md"):
        if label not in readme:
            raise ValueError("Missing measurement scope: " + label)
    for claim in ("zero accuracy tax", "zero throttling", "sota local", "32–0"):
        if claim in readme.casefold():
            raise ValueError("Unsubstantiated claim: " + claim)
    if len(EXCERPTS) != 8 or "all eight decode tests" not in readme:
        raise ValueError("Missing context sweep claim")
    lead = readme.split("## Results on the M5 Air", 1)[1].split("## Quick start", 1)[0]
    peak = {e: max(cases[n]["processPeakMB"] for n in GROUPS["image"] + GROUPS["mixed"])
            for e, cases in rows.items()}
    review = rows["MetalEngine"]["review-32585"]
    for e in ("Ollama", "MLX-VLM"):
        other = rows[e]["review-32585"]
        if f"{other['wall'] - review['wall']:.2f} s sooner than {e}" not in lead:
            raise ValueError(f"32K completion advantage over {e}")
        if f"{1-peak['MetalEngine']/peak[e]:.0%} less" not in lead:
            raise ValueError(f"Peak memory claim for {e}")
    first = rows["MLX-VLM"]["review-32585"]["firstTextMS"] - review["firstTextMS"]
    if f"{first / 1000:.2f} s sooner than MLX-VLM" not in lead:
        raise ValueError("32K first text advantage")
    if f"**{review['processPeakMB']/1000:.2f} GB** of peak memory" not in lead:
        raise ValueError("32K peak memory")
    if f"128 tokens on the 32K code prompt in {review['wall']:.2f} s" not in lead:
        raise ValueError("32K completion time")


def check_details(readme):
    data = json.loads((AIR / "details.json").read_bytes())
    if data["worker"] != json.loads((AIR / "observations.json").read_bytes())["worker"]:
        raise ValueError("Supplementary worker mismatch")
    speech = data["speech"]
    metal, ollama = (speech[k]["firstMS"] for k in ("metal", "ollama"))
    if len(metal) != 12 or not all(a < b for a, b in zip(metal, ollama, strict=True)):
        raise ValueError("Review the paired speech claim")
    for r in speech.values():
        for value in (f'{median(r["firstMS"]):.1f} ms', f'{max(r["firstMS"]):.1f} ms',
                      f'{r["seconds"]/r["wall"]:.2f}×'):
            if value not in readme:
                raise ValueError("Missing speech measurement " + value)
    for off, on in data["cacheMS"].values():
        if f"{off/1000:.2f} s | **{on:.0f} ms** | **{off/on:.0f}×**" not in readme:
            raise ValueError("Conversation reuse changed")
    for rate, last in data["httpFour"].values():
        if f"{rate:.1f} tok/s" not in readme or f"{last:,.1f} ms" not in readme:
            raise ValueError("HTTP burst changed")
    for r in data["http"].values():
        if f'{r["wall"]:.2f} s' not in readme or f'{512/r["wall"]:.1f} tok/s' not in readme:
            raise ValueError("Serial HTTP results changed")
    live = data["live"]
    for value in (f'{live["draft"]/1000:.2f} s', f'{live["stable"]:.0f} ms',
                  f'{live["final"]:.0f} ms', f'{live["names"]} of {live["total"]}'):
        if value not in readme:
            raise ValueError("Live transcript results changed")


def check_performance_notes(notes):
    if notes.count(q8_table(load_q8())) != 1:
        raise ValueError("MLX-VLM precision table differs from the paired measurements")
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


def check_current(root, meta):
    if artifacts.runtime_digest(root) != meta["runtimeSHA256"]:
        raise ValueError("Runtime sources differ from the published measurements")
    release = root / ".build/release"
    bundle = release / "MetalEngine_MetalEngine.bundle"
    shaders = {str(p.relative_to(release)): artifacts.digest(p)
               for p in bundle.rglob("*") if p.is_file()}
    if not shaders or shaders != meta["shaders"]:
        raise ValueError("Local shader bundle differs from the measured bundle")
    if artifacts.digest(release / "lfm3-check") != meta["worker"]:
        raise ValueError("Local CLI worker differs from the measured worker")


def check(current=False):
    readme = (ROOT / "README.md").read_text()
    from release_page import check_page
    historical = check_page(ROOT, readme)
    check_claims(historical)
    check_details(historical)
    check_performance_notes((ROOT / "docs/PERFORMANCE.md").read_text())
    meta = json.loads((AIR / "observations.json").read_bytes())
    if current:
        check_current(ROOT, meta)
        print("Runtime sources, CLI worker and packaged shaders match")
    elif artifacts.runtime_digest(ROOT) != meta["runtimeSHA256"]:
        print("Archived figures only. Current runtime differs from the recorded build.")
    print(f"README matches 278 main, 51 Q8, 34 llama.cpp and 14 resident memory observations. "
          f"Main worker SHA-256 {meta['worker']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", action="store_true",
                        help="Require the exact measured local worker, shader bundle and runtime sources")
    check(parser.parse_args().current)

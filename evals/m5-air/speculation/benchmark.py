"""Isolate and replay same-model verification on an M5. No runtime edits."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / 'profile'), str(HERE.parent / 'repro')]
from replay import inputs, archive
from counters import Channels, integer, string, unit


def build(out):
    shutil.copytree(ROOT / "Sources/MetalEngine", out / "Sources/MetalEngine")
    shutil.copy(ROOT / "Package.swift", out)
    for folder in ("Runtime", "Benchmarks"):
        d = out / "Sources" / folder
        d.mkdir()
        (d / "main.swift").write_text("// Library-only test\n")
    subprocess.run(["patch", "-f", "-p0", "-F0", "-i", HERE / "verify.patch"], cwd=out, check=True)
    subprocess.run(["swift", "build", "-c", "release", "-j", "3", "-Xswiftc", "-enable-testing",
                    "--target", "MetalEngine"], cwd=out, check=True)
    release = out / ".build/release"
    bundle = "MetalEngine_MetalEngine.bundle"
    shutil.copytree(release / bundle, out / bundle)
    subprocess.run(["swiftc", "-swift-version", "6", "-O", "-I", release / "Modules",
                    HERE / "Verify.swift", *sorted((release / "MetalEngine.build").glob("*.swift.o")),
                    "-framework", "ImageIO", "-framework", "CoreGraphics", "-o", out / "verify"],
                   cwd=out, check=True)


def additional_cases():
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(archive.checkpoint_tokenizer_path()))
    rows = "\n".join(f"zone-{i:02d} | bin-{17 + 3*i} | {i*i+4} items" for i in range(24))
    cases = {
        "extract": "Repeat the final eight lines verbatim, including the separators.\n" + rows,
        "transform": "Convert the first eight lines to a JSON array of objects with keys "
                     "zone, bin, count. Only output JSON.\n" + rows,
        "explain": "Explain how a B-tree differs from a hash table. Include a range query example.",
        "implement": "Write a Python function that merges overlapping intervals, with two test cases.",
        "early-stop": "Answer with just one digit. What is 2 + 3?",
    }
    for label, text in cases.items():
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        yield dict(name=label, prefix=[124894, 124899, 5922, 207, *ids, 124900, 207, 124899,
                                      63514, 207, 124901], nextTurn=[124902])


def measure(out, suite, cases, indices, length, rounds, modes):
    meter = Channels(b"Energy Model")

    def sample():
        return {k + string(unit(v)): integer(v, 0) for k, v in meter.changes()
                if "GPU" in k or "DRAM" in k}

    path = out / (suite + ".json")
    path.write_text(json.dumps(cases))
    cmd = [out / "verify", path, indices, str(length), str(rounds), modes, "--meter"]
    with (out / (suite + ".jsonl")).open("x") as results, subprocess.Popen(
            cmd, cwd=out, text=True, stdout=subprocess.PIPE, stdin=subprocess.PIPE) as p:
        for line in p.stdout:
            if line != "begin\n":
                raise RuntimeError(line)
            sample()
            start = time.monotonic()
            p.stdin.write("go\n")
            p.stdin.flush()
            result = p.stdout.readline()
            elapsed = time.monotonic() - start
            energy = sample()
            row = json.loads(result)
            row.update(meterSec=elapsed, mJ=energy["GPUmJ"], energy=energy)
            print(json.dumps(row, separators=(",", ":")), file=results, flush=True)
        if p.wait():
            raise SystemExit(p.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New build and results directory in Scratch")
    parser.add_argument("--suite", choices=["long", "short", "fresh", "boundary", "soak", "memory", "all"], default="all")
    args = parser.parse_args()
    cases = list(inputs())
    out = args.output.resolve()
    out.mkdir()
    build(out)
    if args.suite in ("all", "long"):
        measure(out, "long", cases, "1,5,2", 128, 4, "serial,adaptive,suffix,jacobi")
    if args.suite in ("all", "short"):
        measure(out, "short", cases, "0,3,4", 128, 4, "serial,adaptive")
    if args.suite in ("all", "fresh"):
        measure(out, "fresh", list(additional_cases()), "0,1,2,3,4", 128, 4, "serial,adaptive")
    if args.suite in ("all", "boundary"):
        edge = [dict(name=f"edge-{n}", prefix=cases[1]["prefix"][-(n-1):], nextTurn=cases[1]["nextTurn"])
                for n in (255, 1023, 4095, 8191)]
        measure(out, "boundary", edge, "0,1,2,3", 16, 1, "serial,jacobi")

    if args.suite in ("all", "soak"):
        measure(out, "soak", cases, "2,1,5", 128, 12, "serial,adaptive")
    if args.suite in ("all", "memory"):
        for mode in ("serial", "adaptive"):
            measure(out, "memory-" + mode, cases, "5", 128, 2, mode)


if __name__ == "__main__":
    main()

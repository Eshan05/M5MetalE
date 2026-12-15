"""Run historical workloads against the current checkout in a fresh private directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from restore import HERE, REPO, sha, verify

BASE = HERE.parent
DRIVERS = HERE / "drivers"
sys.path[:0] = [str(BASE / "repro"), str(REPO / "evals/long-context")]
from inputs import cases, resolve
import run

SUITES = ("batch", "media", "http", "speech", "decode", "cli", "concurrent",
          "widths", "agent", "quality", "long", "speech-original")


def command(args, cwd, output=None):
    if output:
        with (cwd / output).open("xb") as stream:
            subprocess.run(args, cwd=cwd, stdout=stream, check=True)
    else:
        subprocess.run(args, cwd=cwd, check=True)


def patch(path, old, new):
    """Only adapt the private staging copy. Stop if the original text changed."""
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Unexpected driver version in {path}")
    path.write_text(text.replace(old, new))


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f)


def build(root):
    if "METAL_TEST_LIB" in os.environ:
        lib = Path(os.environ["METAL_TEST_LIB"])
    else:
        command(["swift", "build", "-c", "release", "-j", "4"], REPO)
        command(["swift", "build", "-c", "release", "-j", "4", "--target", "MetalEngine",
                 "--scratch-path", root / "testing", "-Xswiftc", "-enable-testing"], REPO)
        lib = root / "testing/release"
    objects = sorted((lib / "MetalEngine.build").glob("*.swift.o"))
    if not objects:
        raise FileNotFoundError("SwiftPM library objects")
    outputs = {
        "round10/sync.swift": "round10/joined/sync",
        "round17/media.swift": "round17/share/media",
        "round23/integrated/replay.swift": "round23/replay",
        "round5/matched.swift": "round5/matched",
        "round5/stream.swift": "round5/stream",
        "metal-engine-eval-expansion/media-bench.swift": "metal-engine-eval-expansion/media-bench",
    }
    for src, target in outputs.items():
        folder = (root / target).parent
        folder.mkdir(exist_ok=True, parents=True)
        bundle = "MetalEngine_MetalEngine.bundle"
        if not (folder / bundle).exists():
            shutil.copytree(lib / bundle, folder / bundle)
        # The original quality driver predates Swift 6 actor isolation.
        language = "5" if src.endswith("/media-bench.swift") else "6"
        module = lib if src.startswith("round23/") else REPO / ".build/release"
        flags = ["swiftc", "-swift-version", language, "-O", "-I", module / "Modules"]
        linked = sorted((module / "MetalEngine.build").glob("*.swift.o"))
        command([*flags, DRIVERS / src, *linked, "-framework", "ImageIO",
                 "-framework", "CoreGraphics", "-o", root / target], root)
    command(["swiftc", "metal-engine-jain/thermal.swift", "-o", "metal-engine-jain/thermal"], root)
    return {name: sha(root / name) for name in outputs.values()}


def prepare(root, archive):
    verify()
    run.checkpoint_tokenizer_path()
    root.mkdir(mode=0o700)
    for directory in DRIVERS.iterdir():
        shutil.copytree(directory, root / directory.name)
    # Old Python scripts use sibling directories. Recreate the layout locally.
    (root / "metal-engine").symlink_to(REPO, target_is_directory=True)
    patch(root / "metal-engine-expanded-evals/fixtures.py", "REPO/'ref/speech.wav'",
          "REPO/'evals/reference/speech.wav'")
    helper = root / "metal-engine-expanded-evals/evals.py"
    patch(helper, "root=Path.home()/'.ollama/models'",
          "root=Path(os.environ.get('OLLAMA_MODELS') or Path.home()/'.ollama/models')")
    patch(helper, "'/opt/homebrew/bin/ollama'", "'ollama'")
    # Preserve both measured functions and the arm order. The obsolete
    # pre-optimization binary is not one of the two advertised competitors.
    script = root / "round10/compare.py"
    patch(script, "['base','joined','ollama']", "['joined','ollama']")
    patch(script, "['ollama','joined','base']", "['ollama','joined']")
    patch(script, "assert rows['base']['ids']==rows['joined']['ids']",
          "assert len(rows['joined']['ids']) == len(cases)")
    for name in ("burst", "mixed", "width2", "width3"):
        write(root / f"round10/{name}.json", cases(name))
    for name in ("prompts", "design"):
        write(root / f"round5/{name}.json", cases(name))

    fixtures = root / "metal-engine-expanded-evals/fixtures"
    fixtures.mkdir()
    media = cases("media")
    truth = cases("quality")
    all_inputs = resolve(media + truth + cases("four") + cases("video"), archive, fixtures)
    images = root / "metal-engine-m5-bench"
    images.mkdir()
    for row in all_inputs:
        for key in ("image", "wave", "video"):
            if not row.get(key):
                continue
            src = Path(row[key])
            dest = fixtures / src.name
            if not dest.exists():
                shutil.copyfile(src, dest)
            if src.name in ("earth-512.png", "shapes-512.png"):
                shutil.copyfile(src, images / src.name)
            if src.name == "blue-red.mp4":
                shutil.copyfile(src, root / "round10/blue-red.mp4")
            row[key] = {"png": str(dest)} if key == "image" else str(dest)
    write(root / "round17/images.json", all_inputs[:len(media)])
    write(root / "metal-engine-eval-expansion/cases.json",
          all_inputs[len(media):len(media)+len(truth)])
    replay = []
    for case in run.fixtures():
        prompt = case["prefix"] + case["nextTurn"]
        if len(prompt) == 32640 and case["limit"] == 128:
            replay.append(dict(name=case["name"], prefix=prompt[:-1], nextTurn=prompt[-1:], limit=128))
    if len(replay) != 3:
        raise ValueError("Missing 32K cases")
    write(root / "round23/cases.json", replay)
    binaries = build(root)
    write(root / "build.json", dict(python=sys.version, driverHashes={k: sha(HERE / k)
          for k in ("measure.py", "drivers.json", "kernels.json", "versions.json")},
          checkpoint=run.METADATA["checkpointManifestSHA256"],
          binaries=binaries, sources=source_hashes(), executable=sha(REPO / ".build/release/lfm3-check"),
          swift=subprocess.check_output(["swift", "--version"], text=True),
          macOS=subprocess.check_output(["sw_vers"], text=True)))


def source_hashes():
    return {str(p.relative_to(REPO)): sha(p) for p in (REPO / "Sources").rglob("*") if p.is_file()}


def check_build(root):
    meta = json.loads((root / "build.json").read_bytes())
    if (meta["sources"] != source_hashes() or meta["executable"] != sha(REPO / ".build/release/lfm3-check")
            or any(sha(root / name) != digest for name, digest in meta["binaries"].items())):
        raise ValueError("Build changed. Prepare a fresh workspace.")


def collect(root, suite):
    py = [sys.executable, "-B"]
    if suite == "batch":
        command([*py, "compare.py"], root / "round10")
    elif suite == "media":
        command([*py, "wide-run.py", "confirm", "share,ollama", "2", "0","1","2","3","4","5"],
                root / "round17")
    elif suite == "speech" or suite == "speech-original":
        command([*py, "matched.py" if suite == "speech" else "trial.py"], root / "round5")
    elif suite == "decode":
        command(["./replay","cases.json","8","serial,both"], root / "round23", "check.jsonl")
    elif suite == "cli":
        for i, head in enumerate(("nvfp4","bf16","bf16","nvfp4")):
            command([REPO / "metal", "bench", "--head", head, "--runs", "5", "--max-tokens", "128"],
                    root, f"bench-{i}.json")
    elif suite == "concurrent":
        command([*py, "media.py"], root / "round10")
    elif suite == "http":
        command([*py, BASE / "compare_http.py", root / "http"], REPO)
    elif suite == "agent":
        command([*py, REPO / "evals/opencode/compare.py", root / "agent"], REPO)
    elif suite == "quality":
        folder = root / "metal-engine-eval-expansion"
        for arm in ("native", "ollama"):
            command([*py, "run-media.py", arm], folder, f"{arm}.jsonl")
    elif suite == "long":
        os.environ["LFM3_PREPARED_DECODE"] = "1"
        run.run_native("q8", [{k: c[k] for k in ("name","prefix","nextTurn","limit")}
                              for c in run.fixtures()], root / "prepared.jsonl", 1)
    elif suite == "widths":
        # Use the integrated path for both widths. No synthetic "old" arm.
        for width, n in ((2,8),(3,8),(3,12),(2,12)):
            folder = root / "round10"
            with (folder / f"width{width}-{n}.jsonl").open("xb") as log:
                proc = subprocess.run(["./joined/sync",f"width{width}.json",str(n+1),"nv"],
                                      cwd=folder, input=b"\n", stdout=subprocess.PIPE, check=True)
                banner, warm, *rows = proc.stdout.splitlines()
                if banner != b"ready" or len(rows) != n:
                    raise ValueError("Incomplete partial batch")
                log.write(b"\n".join([warm,*rows]) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("suites", choices=("prepare", *SUITES), nargs="+")
    parser.add_argument("--archive", type=Path, help="Original runs.zip required at preparation")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Benchmarks require assertions")
    root = args.workspace.resolve()
    if "prepare" in args.suites and not args.archive:
        parser.error("prepare requires --archive")
    run.checkpoint_tokenizer_path()
    os.environ.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
                      PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    for suite in args.suites:
        print(time.ctime(), suite, flush=True)
        if suite == "prepare":
            prepare(root, args.archive)
            continue
        check_build(root)
        with (root / f"{suite}.log").open("x") as log:
            for step in ("start","finish"):
                print(step, time.time(), file=log, flush=True)
                command_power = subprocess.check_output(["pmset","-g","batt"], text=True)
                print(command_power, file=log, flush=True)
                if step == "start":
                    collect(root, suite)


if __name__ == "__main__":
    main()

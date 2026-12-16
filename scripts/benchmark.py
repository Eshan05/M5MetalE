#!/usr/bin/env python3
"""Snapshot this checkout, then run exactly one private M5 benchmark job."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT / "evals/benchmarks"))
from artifacts import FIRST_ARCHIVE, FIRST_REVISION


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def snapshot(dest):
    # Include local edits and new sources. Do not inherit build products, a
    # user's evaluation ledger changes, or any local Python environments.
    paths = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
                "Package.swift", "Sources", "metal", "agent", "scripts", "evals",
                "README.md", "LICENSE", "docs", ".github/workflows").split(b"\0")
    digest = hashlib.sha256()
    for name in sorted(filter(None, paths)):
        rel = Path(os.fsdecode(name))
        src = ROOT / rel
        if not src.exists() or "__pycache__" in rel.parts:
            continue
        if src.is_symlink() or not src.is_file():
            raise ValueError(f"Expected a regular source file: {rel}")
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, target)
        digest.update(name + b"\0" + hashlib.sha256(target.read_bytes()).digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["smoke", "regression", "release", "plan", "full"])
    parser.add_argument("results", type=Path, nargs="?", help="new private result directory")
    parser.add_argument("--package", type=Path, help="trusted CI archive with adjacent .sha256")
    parser.add_argument("--baseline", type=Path, help="previous successful same-suite snapshot.json")
    parser.add_argument("--establish-baseline", action="store_true",
                        help="Measure the published v0.1.0 package to seed the release series")
    args = parser.parse_args()
    if args.establish_baseline and (args.suite != "release" or args.baseline):
        parser.error("Only use --establish-baseline for release without --baseline")
    if args.suite == "release" and not (args.baseline or args.establish_baseline):
        parser.error("Pass the previous published --baseline, or --establish-baseline for v0.1.0")
    if not __debug__ or sys.version_info < (3, 12):
        parser.error("Use Python 3.12+ with assertions enabled")
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if chip != "Apple M5":
        parser.error("These measurements require the base Apple M5")
    os.umask(0o077)
    if args.package and args.suite in ("plan", "full"):
        parser.error("Use smoke, regression or release to measure an existing package")
    if args.suite == "release" and not args.package:
        parser.error("Release evidence requires --package and its .sha256 sidecar")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = (args.results or ROOT / ".build" / "benchmarks" / f"{args.suite}-{stamp}").resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / ".build"):
        parser.error("Use a new directory outside the checkout or under .build")
    baseline = args.baseline.resolve(strict=True) if args.baseline else None
    out.mkdir(parents=True)
    env = dict(os.environ, DEVELOPER_DIR="/Library/Developer/CommandLineTools",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", OLLAMA_NO_CLOUD="1", GIT_CEILING_DIRECTORIES=str(out),
               M5_COUNTERS="1", NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    # The standard protocol includes a freshly packed head in each worker's lifetime peak.
    env.pop("METALENGINE_HEAD_CACHE", None)
    env.pop("METAL_CANDIDATE", None)
    if args.package:
        env["METAL_CANDIDATE"] = str(args.package.resolve(strict=True))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        dest = Path(tmp) / "metal-engine"
        details = dict(commit=git("rev-parse", "HEAD").decode().strip(),
                       dirty=bool(git("status", "--porcelain")), source=snapshot(dest),
                       started=datetime.datetime.now(datetime.timezone.utc).isoformat(), chip=chip)
        # The benchmark dispatcher was added after 0.1.0. For that exact archive,
        # restore its original launcher in the disposable checkout only.
        if args.package:
            with args.package.open("rb") as stream:
                expected = hashlib.file_digest(stream, "sha256").hexdigest()
            details["candidateSHA256"] = expected
            if args.establish_baseline and expected != FIRST_ARCHIVE:
                parser.error("Only the pinned v0.1.0 download can establish the release baseline")
            if expected == FIRST_ARCHIVE:
                rev = FIRST_REVISION
                (dest / "metal").write_bytes(git("show", rev + ":metal"))
                details["historicalRuntime"] = rev
        (out / "revision.json").write_text(json.dumps(details, indent=2))
        print(f"Results in {out}", flush=True)
        args = [sys.executable, "-B", "evals/benchmarks/suite.py", args.suite, out]
        if baseline:
            args.append(baseline)
        return subprocess.run(args, cwd=dest, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())

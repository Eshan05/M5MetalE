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
    parser.add_argument("suite", choices=["smoke", "plan", "full"])
    parser.add_argument("results", type=Path, help="new private result directory")
    parser.add_argument("--baseline", type=Path, help="previous successful same-suite snapshot.json")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 12):
        parser.error("Use Python 3.12+ with assertions enabled")
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if chip != "Apple M5":
        parser.error("These measurements require the base Apple M5")
    os.umask(0o077)
    out = args.results.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / ".build"):
        parser.error("Use a new directory outside the checkout or under .build")
    baseline = args.baseline.resolve(strict=True) if args.baseline else None
    out.mkdir(parents=True)
    env = dict(os.environ, DEVELOPER_DIR="/Library/Developer/CommandLineTools",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", OLLAMA_NO_CLOUD="1", GIT_CEILING_DIRECTORIES=str(out),
               M5_COUNTERS="1", NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        dest = Path(tmp) / "metal-engine"
        details = dict(commit=git("rev-parse", "HEAD").decode().strip(),
                       dirty=bool(git("status", "--porcelain")), source=snapshot(dest),
                       started=datetime.datetime.now(datetime.timezone.utc).isoformat(), chip=chip)
        if args.suite != "smoke":
            sys.path.insert(0, str(ROOT / "evals/benchmarks"))
            from history_data import restore
            details["historicalInputs"] = restore(dest)
        (out / "revision.json").write_text(json.dumps(details, indent=2))
        print(f"Results in {out}", flush=True)
        args = [sys.executable, "-B", "evals/benchmarks/suite.py", args.suite, out]
        if baseline:
            args.append(baseline)
        return subprocess.run(args, cwd=dest, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())

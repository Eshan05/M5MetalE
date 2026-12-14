"""A/B/B/A client-visible gaps. Run from repo root after a release build."""
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import verify as v

base = Path(os.environ.get("BENCHMARK_WORK", Path.home()/"Dump/Scratch"))
with tempfile.TemporaryDirectory(dir=base, prefix="http-admission-") as tmp:
    dest = Path(tmp)
    for folder in ("agent", "Sources"):
        shutil.copytree(v.root/folder, dest/folder)
    for source in ("metal", "Package.swift"):
        shutil.copy(v.root/source, dest/source)
    path = dest/"Sources/Runtime/HTTPWorker.swift"
    source = path.read_text()
    v.check(source.count("adaptiveAdmission: true") == 1, "scheduler switch changed")
    path.write_text(source.replace("adaptiveAdmission: true", "adaptiveAdmission: false"))
    subprocess.run(["swift","build","-j","3","-c","release","--product","lfm3-check"],
                   cwd=dest, check=True, stdout=sys.stderr)
    control = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        for block, arm in enumerate(["whole", "adaptive", "adaptive", "whole"]):
            v.cli = (dest if arm=="whole" else v.root)/"metal"
            with v.serve() as call:
                for trial in range(-1,2):
                    signal = threading.Event()
                    first = pool.submit(v.run, call, v.prompts[0], 128, signal)
                    v.check(signal.wait(8), "no active response")
                    late = pool.submit(v.run, call, v.long_prompt, 16)
                    rows = [first.result(), late.result()]
                    digests = [(r["digest"],r["tokens"]) for r in rows]
                    if control is None:
                        control = digests
                    v.check(control == digests, "changed HTTP output")
                    print(json.dumps(dict(block=block, trial=trial, arm=arm, rows=rows)),flush=True)

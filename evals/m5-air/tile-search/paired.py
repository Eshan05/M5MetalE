"""Compare independent workers, alternating first arm and resetting each session."""
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from long_prefill import archive

root = Path(sys.argv[1])
cases = archive.fixtures()[:3]
variant = sys.argv[2]
assert variant in ("after", "select", "final")
sizes = (224, 225, 232, 240, 247, 255, 256, 257) if variant == "after" else (
    128, 224, 241, 257, 288, 300, 320, 321, 352, 384, 385, 416, 424, 448, 449, 480, 512)
if variant == "final":
    sizes = (128, 224, 225, 256, 287, 288, 289, 308, 320, 321, 336, 352, 353, 384,
             385, 397, 416, 417, 439, 448, 449, 467, 480, 481, 512)
rounds = 8 if variant == "after" else 6


def launch(arm):
    return subprocess.Popen([root / arm / "chunks"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)


def step(proc, ids):
    proc.stdin.write(json.dumps(ids) + "\n")
    proc.stdin.flush()
    return proc.stdout.readline().strip().split()


def run(proc, ids):
    if step(proc, []) != ["ready"]:
        raise RuntimeError("Session reset failed")
    end, wall, gpu, digest = step(proc, ids)
    if int(end) != len(ids) or len(digest) != 64 or not 0 < float(gpu) <= float(wall):
        raise RuntimeError("Invalid response")
    return wall, gpu, digest


with launch("ref") as ref, launch(variant) as after:
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("round,case,tokens,first,ref_ms,after_ms,ref_gpu_ms,after_gpu_ms,logits_sha256".split(","))
    for size in sizes:
        ids = cases[0]["prefix"][:size]
        if run(ref, ids)[2] != run(after, ids)[2]:
            raise ValueError("Warmup mismatch")
    for r in range(rounds):
        for j in range(len(sizes)):
            n = sizes[(j + r*3) % len(sizes)]
            for i, case in enumerate(cases):
                ids = case["prefix"][:n]
                order = (ref, after) if (sizes.index(n)+i+r) % 2 == 0 else (after, ref)
                pair = {proc: run(proc, ids) for proc in order}
                a, b = pair[ref], pair[after]
                if a[2] != b[2]:
                    raise ValueError(f"Logits differ at {case['name']} {n}")
                out.writerow([r+1, case["name"], n, "ref" if order[0] is ref else "after",
                              a[0], b[0], a[1], b[1], a[2]])
                sys.stdout.flush()

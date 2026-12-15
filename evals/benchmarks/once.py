"""One measured observation per case and engine, bound to a tested CLI package."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import artifacts
import compare as bench
from context_curve import EXCERPTS
from results import compare_requests, lines


def cases(folder):
    groups = bench.matrix(True, folder)
    # The release matrix already includes the 2K and 32K reviews.
    code = next(c["promptText"] for c in bench.collect.run.fixtures() if c["name"] == "code-review")
    for length, end in EXCERPTS.items():
        if length not in (2049, 32585):
            groups["long"].append(dict(name=f"review-{length}", limit=128, length=length,
                prompt="Review the following code excerpt.\n" + code[184:end] +
                "\nExplain the control flow, enumerate at least eight edge cases and give detailed "
                "regression tests. Use concrete examples and include test code."))
    return groups


def unpack(package, info, target):
    archive = package / "MetalEngine-macos-arm64.tar.gz"
    if artifacts.digest(archive) != info["packageSHA256"]:
        raise ValueError("CLI package mismatch")
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    root = target / "MetalEngine"
    for rel in ["metal", "agent/serve.py", "agent/protocol.py", "agent/batching.py", "agent/native.py"]:
        if (root / rel).read_bytes() != (bench.ROOT / rel).read_bytes():
            raise ValueError(f"Launcher changed: {rel}")
    binary = root / ".build/release"
    verify_cli(binary, info)
    return binary


def verify_cli(binary, info):
    for name, digest in info["artifacts"]["release"].items():
        if name != "metal-engine" and artifacts.digest(binary / name) != digest:
            raise ValueError(f"Packaged resource changed: {name}")


def power():
    return subprocess.check_output(["pmset", "-g", "batt"], text=True).strip()


def q8_schedule(tasks):
    plan = json.loads((bench.AIR / "mlx-q8.json").read_bytes())
    blocks = {str(i): [tasks[n] for n in names]
              for i, (_, names, _) in enumerate(plan["schedule"])}
    if bench.workload_digest(blocks, dict.fromkeys(blocks, 1)) != plan["workload"]:
        raise ValueError("Q8 prompts or media changed")
    return [(group, i, engine, blocks[str(i)])
            for i, (group, _, engines) in enumerate(plan["schedule"]) for engine in engines]


def run(package, out, resume=False, external=None, mlx_q8=False):
    info = json.loads((package / "revision.json").read_bytes())
    if bench.check_models() != info["mlxModel"]:
        raise ValueError("MLX-VLM model differs from packaged run")
    if info["model"] != bench.collect.run.METADATA["checkpointManifestSHA256"]:
        raise ValueError("Checkpoint differs from packaged run")
    out.mkdir(mode=0o700, parents=True, exist_ok=resume)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        binary = unpack(package, info, folder)
        bench.collect.BIN = binary
        sys.modules["serve"].WORKER = binary / "lfm3-check"
        if external:
            from public_cases import load, score
            groups = load(external)
        else:
            groups = cases(folder)
        tasks = {t["name"]: t for ts in groups.values() for t in ts}
        seq = q8_schedule(tasks) if mlx_q8 else list(bench.schedule(groups, False))
        keys = [(g, i, e, t["name"]) for g, i, e, batch in seq for t in batch]
        revision = dict(worker=info["artifacts"]["release"]["lfm3-check"], package=info["packageSHA256"],
                        model=info["model"], count=len(keys), workload=bench.workload_digest(groups))
        if mlx_q8:
            manifest = bench.AIR / "mlx-q8.json"
            revision.update(workload=json.loads(manifest.read_bytes())["workload"],
                            q8Plan=artifacts.digest(manifest),
                            adapter=artifacts.digest(bench.HERE / "vlm.py"))
        record = out / "revision.json"
        raw = out / "requests.jsonl"
        if raw.exists() and not record.exists():
            raise ValueError("Missing provenance for existing measurements")
        if record.exists() and json.loads(record.read_bytes()) != revision:
            raise ValueError("Resume would mix builds or workloads")
        record.write_text(json.dumps(revision, indent=2))
        if not external and not mlx_q8 and info["mode"] == "full" and not raw.exists() and (package / "requests.jsonl").exists():
            # Reuse the first measured block only when its workload digest and executable match.
            original = dict(groups, long=groups["long"][:1])
            if info["workload"] != bench.workload_digest(original):
                raise ValueError("Cannot reuse rows from different prompts")
            with raw.open("x") as log:
                for row in lines(package / "requests.jsonl"):
                    if row["block"] == 0:
                        print(json.dumps(row), file=log)
        seen = set()
        if raw.exists():
            for r in lines(raw):
                key = r["group"], r["block"], r["engine"], r["name"]
                if key in seen or key not in keys:
                    raise ValueError(f"Unexpected existing measurement {key}")
                seen.add(key)
        channel = bench.counters.Channels(b"Energy Model")
        with raw.open("a") as log, (out / "power.log").open("a") as status:
            for group, block, engine, ts in seq:
                pending = [t for t in ts if (group, block, engine, t["name"]) not in seen]
                if not pending:
                    continue
                verify_cli(binary, info)
                print(group, engine, len(pending), flush=True)
                print(group, engine, power(), file=status, flush=True)
                with bench.worker(engine, group, out / f"{group}.log", 32768 if group=="long" else 4096) as (pid, send):
                    for t in pending:
                        bench.energy(channel)
                        r = bench.collect.measure(pid, lambda: send(t))
                        r.update(bench.energy(channel))
                        r.pop("samples")
                        result = score(t, r["text"]) if external else bench.correct(t, r["text"])
                        row = dict(group=group, block=block, engine=engine, name=t["name"], correct=result, **r)
                        print(json.dumps(row, allow_nan=False), file=log, flush=True)
        verify_cli(binary, info)
        rows = lines(raw)
        metrics, checks = compare_requests(rows, keys, tasks, False)
        if external and len(checks) != len(keys):
            raise ValueError("Missing public answer checks")
        snapshot = dict(mode="once", run=revision, checks=checks, metrics=metrics, requests=len(rows),
                        rowsSHA256=artifacts.digest(raw))
        (out / "once.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False)+"\n")
        print(len(rows), "measurements,", sum(checks.values()), "of", len(checks), "checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--external", type=Path)
    mode.add_argument("--mlx-q8", action="store_true", help="Replay the paired 51-request MLX-VLM Q8 comparison")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(OLLAMA_NO_CLOUD="1", HF_HUB_OFFLINE="1", NO_PROXY="localhost,127.0.0.1")
    run(args.package.resolve(), args.output.resolve(), args.resume, args.external, args.mlx_q8)

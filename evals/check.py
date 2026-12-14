#!/usr/bin/env python3
"""Run a declared LFM3 evaluation split. Reserve inputs before exposing any output."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "long-context"))
import run as context

HISTORY = HERE / "seen.jsonl"
CLI = ROOT / ".build/release/lfm3-check"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_key(text):
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    if not normalized:
        raise ValueError("Empty text input")
    return digest(normalized.encode())


def request_keys(request):
    # A common instruction like "Transcribe" can recur across independent clips.
    if "document" in request:
        return {text_key(request["document"]), text_key(request["question"])}
    media = {digest(Path(request[k]).read_bytes()) for k in ("wave", "image", "video") if k in request}
    return media or {text_key(request["prompt"])}


def context_keys(case):
    def user(text):
        return text.rsplit("<|im_start|>user\n", 1)[-1].split("<|im_end|>")[0]
    # The native runner consumes IDs. Also catch relabelled text and shared document cases.
    return {digest(json.dumps(case["prefix"] + case["nextTurn"]).encode()),
            text_key(user(case["prefixText"])), text_key(user(case["promptText"]))}


def reserve(entry, history=HISTORY):
    # One local checkout. Never silently recreate a missing history or free a failed run.
    with history.open("r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        prior = [json.loads(line) for line in stream]
        if not prior:
            raise ValueError("Missing initial evaluation history")
        keys = set(entry["keys"])
        for old in prior:
            if entry["split"] == "holdout" and (
                old["family"] == entry["family"] or keys.intersection(old["keys"])
            ):
                raise ValueError(f"Already exposed in {old['family']}. Use development or regression.")
        if entry not in prior:
            stream.seek(0, os.SEEK_END)
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def prepare(plan, folder):
    mode = plan["mode"]
    if mode == "long-context":
        if plan["cache"] not in ("f16", "q8") or set(plan) != {"family","mode","cache","archive"}:
            raise ValueError("Expected family, mode, cache and archive")
        cases = context.fixtures(folder / plan["archive"])
        if not cases or len({c["name"] for c in cases}) != len(cases):
            raise ValueError("Missing or duplicate context cases")
        return cases, set().union(*map(context_keys, cases))

    if mode not in ("documents", "media-batch") or set(plan) != {"family","mode","cases"}:
        raise ValueError("Expected family, mode and cases")
    cases = plan["cases"]
    if not cases or (mode == "media-batch" and len(cases) > 4):
        raise ValueError("Empty suite or excessive batch size")
    keys, unique = set(), set()
    for case in cases:
        if set(case) != {"request","expected"} or not isinstance(case["expected"], str) or not case["expected"].strip():
            raise ValueError("Each case needs a request and an exact expected string")
        request = case["request"]
        if mode == "documents":
            required, optional = {"document","question"}, {"limit"}
        else:
            required, optional = {"prompt"}, {"limit","wave","image","video","frames","soundtrack"}
            for k in ("image","wave","video"):
                if k in request:
                    request[k] = str((folder / request[k]).resolve(strict=True))
        if not required <= request.keys() <= required | optional:
            raise ValueError("Unexpected or missing request fields")
        fingerprints = request_keys(request)
        identity = (tuple(sorted(fingerprints)), text_key(request.get("prompt", request.get("question"))))
        if identity in unique:
            raise ValueError("Duplicate request in suite")
        unique.add(identity)
        keys.update(fingerprints)
    return cases, keys


def evaluate(plan, cases, out):
    raw = out / "responses.jsonl"
    if plan["mode"] == "long-context":
        inputs = [{k: c[k] for k in ("name", "prefix", "nextTurn", "limit")} for c in cases]
        context.run_native(plan["cache"], inputs, raw, 1)
        rows = list(map(json.loads, raw.read_text().splitlines()))
        if [row["name"] for row in rows] != [c["name"] for c in cases]:
            raise ValueError("Mismatched context replies")
        tokenizer = context.tokenizer()
        return [context.passes(c, context.decode(row["generated"], tokenizer))
                for c, row in zip(cases, rows)]

    requests = [c["request"] for c in cases]
    documents = plan["mode"] == "documents"
    payload = "".join(json.dumps(r) + "\n" for r in (requests if documents else [requests]))
    with raw.open("x") as stream:
        subprocess.run([CLI, "--" + plan["mode"]], input=payload, text=True, stdout=stream, check=True)
    rows = list(map(json.loads, raw.read_text().splitlines()))
    if documents:
        replies = [row["text"] for row in rows]
    else:
        batch, = rows
        replies = batch["text"]
    if not isinstance(replies, list) or len(replies) != len(cases):
        raise ValueError("Mismatched reply count")
    return [reply.strip() == c["expected"].strip() for c, reply in zip(cases, replies)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "regression", "holdout"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    data = args.plan.read_bytes()
    plan = json.loads(data)
    if not re.fullmatch("[a-z0-9][a-z0-9-]*", plan["family"]):
        parser.error("Use a stable lowercase family name")
    cases, keys = prepare(plan, args.plan.resolve().parent)
    context.checkpoint_tokenizer_path()
    files = [Path(__file__), Path(context.__file__)]
    if plan["mode"] == "long-context":
        files += [ROOT / "Package.swift", HERE / "long-context/benchmark.swift"]
        files += sorted(p for p in (ROOT / "Sources").rglob("*") if p.is_file())
    else:
        shaders = sorted((CLI.parent / "MetalEngine_MetalEngine.bundle").rglob("*.metal"))
        if not shaders:
            parser.error("Build the release CLI and shaders first")
        files += [CLI, *shaders]
    entry = dict(split=args.split, family=plan["family"], keys=sorted(keys), plan=digest(data))
    run = dict(**entry, model=context.METADATA["checkpointManifestSHA256"],
               files={str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in files})
    if plan["mode"] == "long-context":
        run["cases"] = digest(json.dumps(cases, sort_keys=True).encode())
    reserve(entry)
    out = args.output.resolve()
    out.mkdir(parents=True)
    (out / "plan.json").write_bytes(data)
    (out / "run.json").write_text(json.dumps(run, indent=2))
    passed = evaluate(plan, cases, out)
    if plan["mode"] == "media-batch" and keys != set().union(*(request_keys(c["request"]) for c in cases)):
        raise ValueError("Media changed during evaluation")
    failures = [i for i, ok in enumerate(passed, 1) if not ok]
    result = dict(split=args.split, family=plan["family"], passed=sum(passed),
                  total=len(cases), failed_one_based=failures)
    (out / "score.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return int(bool(failures))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Evaluation incomplete: {exc}")

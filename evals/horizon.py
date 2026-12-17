#!/usr/bin/env python3
"""Multi-turn development probes for the actual serialized Metal worker."""
import argparse
import json
import sqlite3
from pathlib import Path
import sys
import time

import check
import horizon_cases as cases

sys.path.insert(0, str(check.ROOT / "agent"))
import serve
from protocol import Decoder, render

TASKS = {
    "knowledge": cases.knowledge,
    "coding": cases.coding,
    "warehouse": cases.warehouse,
    "compact": lambda: cases.knowledge(compact=True),
    "feedback": cases.coding,
}
RECALL = {"knowledge", "compact"}
SYSTEM = {
    "knowledge": ("Act as a dispatch clerk. Use only the register and confirmed updates in this "
                  "conversation. Updates supersede older records. Ignore rejected and proposed "
                  "changes. Reply with the exact requested value only, or UNKNOWN if unavailable. "
                  "Keep identifiers and leading zeros intact."),
    "coding": ("Maintain one SQLite query across this conversation. Apply each change to the "
               "previous requirements, retaining all others unless replaced. Return a complete "
               "single SELECT or WITH query only. No explanation or markdown. Use only SQLite "
               "core functions. Prices are integer cents. An empty total is zero."),
}


def grade(name, answer, expected, reason):
    if reason != "stop":
        return False, reason
    if name not in RECALL:
        return cases.sql_score(answer, expected)
    ok = answer.strip() == expected
    return ok, "passed" if ok else "wrong value"


def generate(worker, messages, limit):
    request, tools = render(dict(messages=messages, max_tokens=limit))
    decoder = Decoder(tools)
    text, piece_bytes, first = [], [], None
    before = time.monotonic()
    with worker.turn(request) as stream:
        start = next(stream)
        if not start.startswith("start "):
            raise RuntimeError(start)
        _, count, cached = start.split()
        for line in stream:
            if line.startswith("done "):
                _, reason, generated = line.split()
                break
            chunk = decoder.push(line)
            if first is None and chunk.strip():
                first = time.monotonic() - before
            text.append(chunk)
            # Detect different token boundaries when the reply re-enters the prompt.
            piece_bytes.append(len(chunk.encode("utf-8")))
        else:
            raise RuntimeError("Missing terminal event")
    if reason not in {"stop", "length"} or int(count) + limit > 32768:
        raise RuntimeError("Unexpected stop or insufficient context for this turn")
    if decoder.calls or (reason == "stop" and decoder.state != "text"):
        raise RuntimeError("Invalid worker response")
    return dict(answer="".join(text), visible_piece_bytes=piece_bytes, reason=reason, prompt_tokens=int(count),
                cached_tokens=int(cached), generated=int(generated), first_s=first,
                total_s=time.monotonic() - before)


def conversation(name, turns, worker, *, responder=None):
    messages = [dict(role="system", content=SYSTEM["knowledge" if name in RECALL else "coding"])]
    limit = 32 if name in RECALL else 240
    feedback = None
    for number, (prompt, expected) in enumerate(turns, 1):
        if feedback:
            prompt = f"SQLite rejected the last query ({feedback}). Fix it while applying this change.\n" + prompt
        messages.append(dict(role="user", content=prompt))
        result = (responder or generate)(worker, messages, limit)
        messages.append(dict(role="assistant", content=result["answer"]))
        passed, detail = grade(name, result["answer"], expected, result["reason"])
        if name == "feedback":
            feedback = cases.diagnostic(result["answer"])
            result["diagnostic"] = feedback
        yield dict(suite=name, turn=number, passed=passed, detail=detail, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", type=Path, default=check.CLI)
    parser.add_argument("--suite", choices=TASKS, action="append")
    parser.add_argument("--report-only", action="store_true",
                        help="Keep model misses visible without failing a completed development run")
    args = parser.parse_args()
    if args.suite and len(args.suite) != len(set(args.suite)):
        parser.error("Repeat --suite only for different conversations")
    serve.WORKER = args.worker.resolve(strict=True)
    check.context.checkpoint_tokenizer_path()
    shaders = sorted((serve.WORKER.parent / "MetalEngine_MetalEngine.bundle").rglob("*.metal"))
    if not shaders:
        parser.error("Missing packaged shaders")
    files = [serve.WORKER, *shaders, Path(__file__), Path(cases.__file__), Path(check.__file__),
             *sorted((check.ROOT / "agent").glob("*.py"))]
    flags = ["--prepared", "--fast-head"]
    plan = {name: list(TASKS[name]()) for name in args.suite or TASKS}
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(dict(system=SYSTEM, conversations=plan), indent=2).encode()
    (out / "plan.json").write_bytes(payload)
    entry = dict(family="horizon-dispatch-sql-v1", split="development", plan=check.digest(payload),
                 keys=sorted({check.text_key(q) for turns in plan.values() for q, _ in turns}))
    meta = dict(**entry, sqlite=sqlite3.sqlite_version, model=check.context.METADATA["checkpointManifestSHA256"], flags=flags,
                files={str(f): check.digest(f.read_bytes()) for f in files})
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    check.reserve(entry)
    scores = {}
    with (out / "responses.jsonl").open("x") as raw:
        for name, turns in plan.items():
            worker = serve.Worker(*flags)
            try:
                worker.start()
                rows = []
                for row in conversation(name, turns, worker):
                    raw.write(json.dumps(row) + "\n")
                    raw.flush()
                    rows.append(row)
                scores[name] = dict(passed=sum(r["passed"] for r in rows), turns=len(rows),
                                    failed=[r["turn"] for r in rows if not r["passed"]],
                                    last_five=sum(r["passed"] for r in rows[-5:]),
                                    max_input=max(r["prompt_tokens"] for r in rows))
                print(name, scores[name], flush=True)
            finally:
                worker.close()
    (out / "score.json").write_text(json.dumps(scores, indent=2))
    return int(not args.report_only and any(v["failed"] for v in scores.values()))


if __name__ == "__main__":
    sys.exit(main())

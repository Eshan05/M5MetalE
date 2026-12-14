"""Replay the same prompt IDs against two local release builds on a single GPU."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "long-context"
sys.path.insert(0, str(ARCHIVE.parent))
sys.path.insert(0, str(ARCHIVE))
import check
import run as archive


def controls():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(archive.checkpoint_tokenizer_path()))

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    # Move a record, remove it, and replace the answer while keeping the
    # same question and distractors. Place the split at exact cache boundaries.
    filler = ids("".join(f"Log {i}: pallet {(i * 19) % 101} cleared dock {i % 7}.\n" for i in range(1600)))
    scenarios = (
        ("routing", "Orion preliminary tag: A14. Orchid final tag: K17.",
         "Orion final routing tag", "What is Orion's final routing tag?", "B62", "C86"),
        ("api", "Cobalt v1 retained read_config. Quartz v2 retains read_options.",
         "Cobalt v2 retained method", "Which method does Cobalt v2 retain?", "parse_env", "load_env"),
        ("handoff", "Kestrel uses desk 702. Keswick uses desk 720. Desk 720 owner: Devin.",
         "Desk 702 owner", "Who owns Kestrel's desk?", "Mira", "Omar"),
        ("locale", "Pune 09:00 meeting room: Hill. Mumbai 14:00 meeting room: Bay.",
         "Pune 14:00 meeting room", "Which room hosts Pune at 14:00?", "Café", "पुणे"),
    )
    tail = [124900, 207, 124899, 63514, 207] + ids("Acknowledged.") + [124900, 207]
    for i, n in enumerate((511, 512, 513, 1023, 1025, 4095, 4097, 8193)):
        domain, distractors, field, query, primary, alternate = scenarios[i % len(scenarios)]
        header = [124894, 124899, 5922, 207] + ids("Remember these records.\n" + distractors + "\n")
        question = [124899, 5922, 207] + ids(
            query + " Return only the exact value, or UNKNOWN if absent."
        ) + [124900, 207, 124899, 63514, 207, 124901, 124902]
        for label, tag, pos in (("early", primary, 0), ("middle", primary, 0.5),
                                ("late", primary, 1), ("changed", alternate, 0.5),
                                ("absent", "UNKNOWN", 0.5)):
            record = f"\n{field}: {tag}.\n" if label != "absent" else "\nReview pending.\n"
            note = ids(record)
            room = n - len(header) - len(tail) - len(note)
            # Cut between log entries. Re-encode the joined text so a boundary
            # never introduces a token sequence the normal tokenizer cannot emit.
            text = tok.decode(filler[:room - 8], skip_special_tokens=False)
            text = text[:text.rfind("\n") + 1]
            cut = text.rfind("\n", 0, int(len(text) * pos)) + 1
            source = tok.decode(header, skip_special_tokens=False) + text[:cut] + record + text[cut:]
            end = tok.decode(tail, skip_special_tokens=False)
            gap = n - len(ids(source + end))
            prefix = ids(source + " x" * gap + end)
            both = prefix + question
            if len(prefix) != n or ids(tok.decode(both, skip_special_tokens=False)) != both:
                raise ValueError(f"noncanonical prompt at {n} for {label}")
            yield dict(name=f"{domain}-{n}-{label}", prefix=prefix, nextTurn=question,
                       prefixText=tok.decode(prefix, skip_special_tokens=False),
                       promptText=tok.decode(both, skip_special_tokens=False),
                       limit=16, exact=True, expected=[tag])


def register_controls(cases):
    # New positions of the same record are deliberately in one seen family.
    keys = set().union(*(check.context_keys(c) for c in cases))
    check.reserve(dict(split="development", family="prefill-records", keys=sorted(keys),
                       plan=check.digest(json.dumps(cases, sort_keys=True).encode())))


def document_plan(cases):
    def user(text):
        return text.rsplit("<|im_start|>user\n", 1)[1].split("<|im_end|>")[0]

    requests = [dict(request=dict(document=user(c["prefixText"]), question=user(c["promptText"]),
                                  limit=c["limit"]), expected=c["expected"][0]) for c in cases]
    return dict(family="prefill-records", mode="documents", cases=requests)


def quality(work, cases):
    # Reuse the original split-turn benchmark, with just one independent
    # greedy response per case. No answer key is supplied to the engine.
    fixtures = [{k: c[k] for k in ("name", "prefix", "nextTurn", "limit")} for c in cases]
    with (work / "cases.json").open("x") as f:
        json.dump(fixtures, f)
    env = dict(os.environ, CACHE="q8", TRIALS="1", REPLAYS="1", BENCH_PAUSE="0",
               LFM3_PREPARED_DECODE="1", NSUnbufferedIO="YES")
    for arm in ("ref", "after"):
        with (work / (arm + ".jsonl")).open("x") as raw:
            subprocess.run([work / arm / "quality"], cwd=work, env=env, stdout=raw, check=True)


# Cross the prefill fusion and padding thresholds in one live session.
BOUNDARIES = (1, 2, 31, 32, 33, 64, 65, 95, 96, 97, 98, 127, 128, 129, 160, 191, 192, 224, 255, 256,
              257, 288, 320, 321, 352, 353, 384, 385, 416, 417, 448, 449, 480, 481, 511, 512, 513, 97, 96, 1)


def chunks(work, cases, boundaries=False):
    """Keep only one arm running at a time, reversing execution order after each chunk."""
    def step(worker, ids):
        worker.stdin.write(json.dumps(ids) + "\n")
        worker.stdin.flush()
        line = worker.stdout.readline().strip()
        if not line or (not ids and line != 'ready'):
            raise RuntimeError('Worker stopped or rejected reset')
        return line.split()

    def worker(arm):
        return subprocess.Popen([work / arm / "chunks"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    target = work / ('boundaries.csv' if boundaries else 'chunks.csv')
    with worker("ref") as ref, worker("after") as after, target.open('x') as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(['name', 'end', 'first', 'ref_ms', 'after_ms', 'ref_gpu_ms', 'after_gpu_ms', 'logits_sha256'])
        for proc in (ref, after):
            step(proc, [])
            step(proc, cases[0]['prefix'][:512])
        for i, case in enumerate(cases[:3]):
            ids = case['prefix'] + case['nextTurn']
            for proc in (ref, after):
                step(proc, [])
            sizes = (512,) * ((len(ids) + 511) // 512)
            if boundaries:
                sizes = BOUNDARIES if i % 2 == 0 else BOUNDARIES[::-1]
            start = 0
            for j, size in enumerate(sizes):
                chunk = ids[start:start+size]
                if boundaries and len(chunk) != size:
                    raise ValueError('Prompt too short for prefill boundary checks')
                order = (ref, after) if (i + j) % 2 == 0 else (after, ref)
                results = {proc: step(proc, chunk) for proc in order}
                a, b = results[ref], results[after]
                if a[0] != b[0] or int(a[0]) != start + len(chunk) or a[3] != b[3]:
                    raise ValueError(f"Context or logit mismatch: {case['name']} at {start}")
                out.writerow([case['name'], a[0], 'ref' if order[0] is ref else 'after',
                              a[1], b[1], a[2], b[2], a[3]])
                start += len(chunk)
                f.flush()


def speed(work, cases):
    hashes = {r["name"]: r["hash"] for r in map(json.loads, (HERE.parent / "profile/rows.jsonl").read_text().splitlines())
              if r["context"] == 32640 and r["mode"] == "plain"}
    prompts = json.dumps([{k: c[k] for k in ("name", "prefix", "nextTurn")} for c in cases[:3]])
    with (work / "paired.csv").open("x") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("round,arm,name,prefill_s,first_id_s,decode_tps,peak_mb,thermal,sha256".split(","))
        for r in range(2):
            for i, prompt in enumerate(cases[:3]):
                name = prompt["name"]
                for arm in (("ref", "after") if (r+i) % 2 == 0 else ("after", "ref")):
                    row = subprocess.check_output([work / arm / "measure", name],
                                                  input=prompts, text=True).strip().split(",")
                    if row[0] != name or row[-1] != hashes[name]:
                        raise ValueError(f"generation changed for {name}")
                    out.writerow([r+1, arm, *row])
                    f.flush()


def summarize(work, probes):
    # Only carry digests and per-case scores into the repo. Keep full logs local.
    cases = archive.fixtures() + probes
    inputs = [{k: c[k] for k in ("name", "prefix", "nextTurn", "limit")} for c in cases]
    if json.loads((work / "cases.json").read_text()) != inputs:
        raise ValueError("Full-context inputs do not match")
    rows = [list(map(json.loads, (work / (arm + ".jsonl")).read_text().splitlines()))
            for arm in ("ref", "after")]
    docs = list(map(json.loads, (work / "doc-check/responses.jsonl").read_text().splitlines()))
    plan = json.loads((work / "doc-check/plan.json").read_text())
    checkpoint = archive.tokenizer()
    scored = []
    if len(docs) != len(probes) or plan != document_plan(probes):
        raise ValueError("Incomplete or mismatched document run")
    documents = {p["name"]: row for p, row in zip(probes, docs, strict=True)}
    for case, before, after in zip(cases, *rows, strict=True):
        if before["name"] != case["name"] or after["name"] != case["name"]:
            raise ValueError("Mismatched response order")
        output = after["generated"]
        if before["generated"] != output or before["finalContext"] != after["finalContext"]:
            raise ValueError(f"generation changed for {case['name']}")
        digest = check.digest(json.dumps(output, separators=(",", ":")).encode())
        text = archive.decode(output, checkpoint)
        passed = archive.passes(case, text)
        extra = ["", "", ""]
        split = "regression"
        if case["name"] in documents:
            split = "development"
            expected = case["expected"][0]
            record = documents[case["name"]]
            passed = text.strip() == expected
            hit = "" if expected == "UNKNOWN" else int(expected in "\n".join(record["evidence"]))
            extra = [int(record["text"].strip() == expected), record["attempts"], hit]
        scored.append([split, case["name"], len(case["prefix"]), len(output), digest, int(passed), *extra])
    with (work / "answers.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "name", "prefix_ids", "output_ids", "matched_sha256", "full_pass",
                         "document_pass", "attempts", "answer_in_passages"])
        writer.writerows(scored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("mode", choices=["chunks", "boundaries", "speed", "quality", "documents", "summary"])
    args = parser.parse_args()
    cases = archive.fixtures()
    if args.mode in ("chunks", "boundaries"):
        chunks(args.work.resolve(), cases, boundaries=args.mode == "boundaries")
    elif args.mode == "speed":
        speed(args.work.resolve(), cases)
    else:
        probes = list(controls())
        if args.mode == "summary":
            summarize(args.work, probes)
        elif args.mode == "documents":
            with (args.work / "documents.json").open("x") as plan:
                json.dump(document_plan(probes), plan)
        else:
            register_controls(probes)
            quality(args.work.resolve(), cases + probes)

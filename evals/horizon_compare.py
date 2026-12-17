"""Development accuracy comparison. Run with the prepared MLX-VLM Python."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

import horizon as h

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "benchmarks"))


def prompt(tokenizer, messages, limit):
    request, _ = h.render(dict(messages=messages, max_tokens=limit))
    pieces = request["pieces"]
    text = tokenizer.id_to_token(124894) + "".join(
        tokenizer.id_to_token(x) if isinstance(x, int) else x for x in pieces)
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    controls = [124894] + [x for x in pieces if isinstance(x, int)]
    if [i for i in ids if i >= 124893] != controls or len(ids) + limit > 32768:
        raise ValueError("Unexpected template control or prompt overflow")
    return text, ids


def ollama(base, text, ids, limit):
    body = dict(model=h.check.context.MODEL, raw=True, stream=True, prompt=text,
                options=dict(num_ctx=32768, temperature=0, seed=42, num_predict=limit))
    start = time.monotonic()
    first = final = None
    output = []
    with urlopen(Request(base + "/api/generate", json.dumps(body).encode(),
                         {"Content-Type": "application/json"}), timeout=240) as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("error"):
                raise RuntimeError(event["error"])
            chunk = event.get("response", "")
            if first is None and chunk.strip():
                first = time.monotonic() - start
            output.append(chunk)
            if event.get("done"):
                final = event
    if not final or final.get("done_reason") not in {"stop", "length"}:
        raise ValueError("Incomplete Ollama response")
    if final["prompt_eval_count"] != len(ids):
        raise ValueError(f"Prompt counts differ {final['prompt_eval_count']} vs {len(ids)}")
    return dict(answer="".join(output), reason=final["done_reason"], generated=final["eval_count"],
                first_s=first, total_s=time.monotonic() - start)


def evaluate(out, tokenizer, factory, plan):
    with (out / "responses.jsonl").open("x") as stream:
        scores = {}
        for name, turns in plan.items():
            backend = factory()
            def respond(_, messages, limit):
                text, ids = prompt(tokenizer, messages, limit)
                result = backend(text, ids, limit)
                return dict(prompt_tokens=len(ids), prompt_sha256=h.check.digest(text.encode()), **result)
            rows = []
            for row in h.conversation(name, turns, None, responder=respond):
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                rows.append(row)
            scores[name] = dict(passed=sum(r["passed"] for r in rows), turns=len(rows),
                                failed=[r["turn"] for r in rows if not r["passed"]],
                                last_five=sum(r["passed"] for r in rows[-5:]),
                                max_input=max(r["prompt_tokens"] for r in rows))
            print(name, scores[name], flush=True)
    (out / "score.json").write_text(json.dumps(scores, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["ollama", "mlx", "mlx-q8"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    from tokenizers import Tokenizer
    import compare
    model_hash = compare.check_models()
    tokenizer = Tokenizer.from_file(str(compare.MODEL / "tokenizer.json"))
    plan = {name: list(make()) for name, make in h.TASKS.items()}
    payload = json.dumps(dict(system=h.SYSTEM, conversations=plan), indent=2).encode()
    entry = dict(family="horizon-dispatch-sql-v1", split="development", plan=h.check.digest(payload),
                 keys=sorted({h.check.text_key(q) for turns in plan.values() for q, _ in turns}))
    h.check.reserve(entry)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_bytes(payload)
    files = [Path(__file__), Path(h.__file__), Path(h.cases.__file__), Path(h.check.context.__file__),
             HERE.parent / "agent/protocol.py", HERE / "horizon_mlx.py", HERE / "benchmarks/compare.py", Path(h.check.__file__)]
    meta = dict(**entry, engine=args.engine, mlx_model=model_hash,
                model=h.check.context.METADATA["checkpointManifestSHA256"],
                files={str(f): h.check.digest(f.read_bytes()) for f in files},
                versions={k: importlib.metadata.version(k) for k in ("mlx", "mlx-vlm", "tokenizers")})
    if args.engine == "ollama":
        with h.check.context.ollama_server(out / "server.log") as (base, _):
            with urlopen(base + "/api/version", timeout=5) as response:
                meta["versions"]["ollama"] = json.load(response)["version"]
            (out / "run.json").write_text(json.dumps(meta, indent=2))
            evaluate(out, tokenizer, lambda: lambda *a: ollama(base, *a), plan)
    else:
        (out / "run.json").write_text(json.dumps(meta, indent=2))
        from horizon_mlx import load
        evaluate(out, tokenizer, load(compare.MODEL, args.engine == "mlx-q8"), plan)


if __name__ == "__main__":
    main()

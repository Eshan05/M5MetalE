"""Compare localhost OpenAI streaming from the two runtimes with one client.

Run after building lfm3-check, with Ollama already installed. Uses only the
pinned local checkpoint. The output directory must be new.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals/long-context"))
from run import MODEL, ollama_server, tokenizer

PROMPTS = {
    "warmup": "Write a short introduction to mechanical clocks.",
    "compiler": "Describe how a compiler optimizes a loop. Give three worked examples.",
    "planning": "Plan a 3-day school science exhibition with a timetable, materials, and backup arrangements.",
    "summary": "Compare tides with waves for a new sailor. Write six annotated examples that use different coastal settings.",
    "code": "Write Python code for a bounded queue, including tests for its boundary conditions. Explain the design.",
}
http = build_opener(ProxyHandler({}))


@contextmanager
def endpoint(arm, output, block):
    if arm == "ollama":
        with ollama_server(output / f"local-{block}.log") as (base, _):
            yield base + "/v1", "local"
        return
    key = secrets.token_hex(32)
    process = subprocess.Popen([ROOT / "metal", "serve", "--port", "0"], start_new_session=True,
                               env={**os.environ, "METALENGINE_KEY": key}, stderr=subprocess.PIPE,
                               text=True)
    try:
        line = process.stderr.readline().strip()
        base = line.split(" · ")[-1]
        if not base.startswith("http://127.0.0.1:") or not base.endswith("/v1"):
            raise RuntimeError("Metal server failed to start: " + line)
        yield base, key
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        process.stderr.close()


def measure(base, key, name):
    body = dict(model=MODEL, messages=[dict(role="user", content=PROMPTS[name])],
                stream=True, stream_options={"include_usage": True}, max_tokens=128, temperature=0)
    request = Request(base + "/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    start = time.perf_counter()
    pieces = []
    usage = reason = None
    with http.open(request, timeout=120) as response:
        for frame in response:
            if not frame.startswith(b"data:"):
                continue
            data = frame[5:].strip()
            if data == b"[DONE]":
                wall = time.perf_counter() - start
                break
            row = json.loads(data)
            if "error" in row:
                raise RuntimeError(row["error"])
            usage = row.get("usage") or usage
            for c in row["choices"]:
                reason = c.get("finish_reason") or reason
                text = c["delta"].get("content")
                if text:
                    if not pieces:
                        first = time.perf_counter() - start
                    pieces.append(text)
        else:
            raise ValueError("No final SSE frame")
    if not usage or not pieces or not reason:
        raise ValueError("Incomplete response or missing token usage")
    return dict(case=name, firstMS=1000 * first, wallMS=1000 * wall, prompt=usage["prompt_tokens"],
                tokens=usage["completion_tokens"], reason=reason, answer="".join(pieces))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    out = parser.parse_args().destination
    tokenizer()
    out.mkdir(mode=0o700)
    os.environ["OLLAMA_CONTEXT_LENGTH"] = "32768"
    with (out / "http.jsonl").open("x") as f:
        for block, arm in enumerate(["metal", "ollama", "ollama", "metal"]):
            tasks = list(PROMPTS)[1:]
            if block >= 2:
                tasks.reverse()
            with endpoint(arm, out, block) as (base, key):
                for name in ["warmup", *tasks]:
                    row = measure(base, key, name)
                    print(json.dumps(dict(block=block, arm=arm, **row)), file=f, flush=True)
                    print(arm, name, row["prompt"], row["tokens"], round(row["wallMS"]), flush=True)


if __name__ == "__main__":
    main()

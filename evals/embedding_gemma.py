"""Focused embedding parity check. Requires a local Ollama with embeddinggemma-2:440m."""
import argparse
import base64
import concurrent.futures
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "evals/m5-air/repro/fixtures"
MODEL = "embeddinggemma-2:440m"


def request(url, body=None, token=None, status=200):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            code, result = r.status, json.load(r)
    except urllib.error.HTTPError as e:
        code, result = e.code, json.load(e)
    if code != status:
        raise RuntimeError(f"{url}: expected {status}, got {code}")
    return result


def cases():
    yield "short", "hello"
    yield "question", "search_query: where did my files go?"
    yield "Swift", "func ok() -> Bool {\n    return true\n}"
    yield "multilingual", "Pune पुणे தமிழ் 北京 😀"
    yield "combining", "Cafe\u0301 déjà vu ⌘K \u212a"
    yield "Bengali", "হয়ে হয় নিয়ে হয়েছে গিয়ে যায় বড়"
    yield "markers", "<bos>this is <eos> a test"
    yield "sentence", "the quick brown fox jumps over the lazy dog"
    yield "spaces", "  a  b\n\t\n"
    yield "task", "task: search result | query: cost management"
    yield "sliding", "A piece of source code. " * 110
    yield "Python", "def solve(x: list[str]):\n    return [s.lower() for s in x if s]  # naïve"
    yield "identifier", "src/cache.ts: replace getHTTPClientV2, handling 429 and retry-after"
    yield "long", "Find the matching key. " * 330 + "Key 71 lives in the mountains."
    yield "limit", " word" * 8190
    # Exercise both sides of the projection, attention and expansion thresholds,
    # and misaligned slabs beyond both edges of the sliding window.
    for length in (15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 191, 192, 257, 515, 1023, 1024, 1025, 1057):
        pattern = (" red", " green", " blue", " orange", " yellow", " purple")
        yield f"boundary-{length}", "".join(pattern[i % len(pattern)] for i in range(length-2))
    # Repeated IDs at different positions can share only the initial projection.
    yield "indexed-code", "".join(f"let key{i} = lookup(table, {i % 37})\n" for i in range(160))
    # All image patches have the same token ID but different feature vectors.
    yield "long-joint", dict(text="Find the word. " * 220,
                             image=base64.b64encode((FIXTURES / "shapes-512.png").read_bytes()).decode())
    for name in ("shapes-512.png", "invoice-q38.jpg", "screen1080.png", "shipments.png"):
        text = "Find this bug" if name == "screen1080.png" else ""
        yield name, dict(text=text, image=base64.b64encode((FIXTURES / name).read_bytes()).decode())


def check_modes(cli, route, token):
    text = "Find the queue implementation"
    examples = [
        ("raw", None, ""),
        ("query", None, "task: search result | query: "),
        ("code-query", None, "task: code retrieval | query: "),
        ("document", None, "title: none | text: "),
        ("document", "Queue", "title: Queue | text: "),
    ]
    concurrent_cases = []
    for mode, title, prefix in examples:
        raw = request(route, dict(model=MODEL, input=prefix + text), token)
        value = dict(text=text, title=title) if title else text
        body = dict(model=MODEL, mode=mode, input=value)
        assert request(route, body, token) == raw, mode
        concurrent_cases.append((body, raw))
        args = [cli, "embed", "--mode", mode]
        if title:
            args.extend(["--title", title])
        assert json.loads(subprocess.check_output(args, input=text.encode())) == raw, mode
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        replies = pool.map(lambda pair: request(route, pair[0], token), concurrent_cases)
        assert list(replies) == [expected for _, expected in concurrent_cases]
    batch = [{"title": "Queue", "text": text}, "é"]
    raw = request(route, dict(model=MODEL, input=["title: Queue | text: " + text, "title: none | text: é"]), token)
    assert request(route, dict(model=MODEL, mode="document", input=batch), token) == raw
    for mode, value in [("unknown", text), ("document", {"title": "", "text": text}),
                        ("query", " word"*8190), ("code-query", {"image": "/9j/"})]:
        request(route, dict(model=MODEL, mode=mode, input=value), token, 400)
    print("Passed CLI and HTTP retrieval modes, title, batch and size checks.")


def check(base, token, ollama):
    route = base + "/v1/embeddings"
    request(route, {}, status=401)
    request(base + "/v1/chat/completions", {}, token, 404)
    models = request(base + "/v1/models", token=token)
    assert [m["id"] for m in models["data"]] == [MODEL]
    for invalid in ("", [], {"image": "/etc/hosts"}, {"image": "iVBORw0KGgo="}, " word"*8193):
        request(route, dict(model=MODEL, input=invalid), token, 400)
    results = []
    for name, value in cases():
        body = dict(model=MODEL, input=value)
        other = request(ollama + "/api/embed", dict(body, truncate=False, options=dict(num_ctx=8192)))
        start = time.monotonic()
        ours = request(route, body, token)
        elapsed = (time.monotonic() - start)*1000
        a, b = other["embeddings"][0], ours["data"][0]["embedding"]
        tokens = ours["usage"]["prompt_tokens"]
        if name in ("indexed-code", "long-joint"):
            assert tokens >= 1024, (name, tokens)
        if name.startswith("boundary-"):
            assert tokens == int(name.split("-")[1]), (name, tokens)
        assert other["prompt_eval_count"] == tokens, (name, tokens, other["prompt_eval_count"])
        assert len(a) == len(b) == 768
        assert abs(math.hypot(*b)-1) < 1e-5
        cosine = math.fsum(x*y for x, y in zip(a, b)) / (math.hypot(*a)*math.hypot(*b))
        print(json.dumps(dict(case=name, tokens=tokens, cosine=cosine, single_http_ms=elapsed)), flush=True)
        assert cosine >= .995, (name, cosine)
        results.append((value,b))

    def compare(pair):
        value, expected = pair
        actual = request(route, dict(model=MODEL, input=value), token)
        assert actual["data"][0]["embedding"] == expected

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compare, results[:4]))
    batch = request(route, dict(model=MODEL, input=[v for v,_ in results[:4]]), token)
    assert [e["index"] for e in batch["data"]] == list(range(4))
    assert [e["embedding"] for e in batch["data"]] == [v for _,v in results[:4]]
    # Vary neighbours, positions, occupancy and the sequence split point.
    # Every text must give exactly the same floats as its standalone call.
    text = [(v, ref) for v, ref in results if isinstance(v, str) and len(v) < 1200]
    boundary = {name: pair for (name, _), pair in zip(cases(), results, strict=True)}
    # The short single-query path and general batched encoder must agree
    # across partial tiles, the workspace cutoff and four-plan eviction.
    for n in (16, 17, 32, 33, 64, 65, 15, 16, 31, 63, 64, 16):
        compare(boundary[f"boundary-{n}"])
    # Change the content while reusing the same short-query plan. The
    # independent grouped path uses the original staged projection.
    for n in (3, 15, 16, 17, 31, 32, 33, 63, 64):
        values = [word * (n-2) for word in (" red", " purple")]
        grouped = request(route, dict(model=MODEL, input=values), token)
        assert grouped["usage"]["prompt_tokens"] == 2*n
        a, b = [entry["embedding"] for entry in grouped["data"]]
        assert a != b
        for value, expected in ((values[0], a), (values[1], b), (values[0], a)):
            compare((value, expected))
    # Exact capacity, one over, standalone boundary, duplicates and out-of-order groups.
    packed = [boundary[f"boundary-{n}"] for n in (127, 127, 17, 17, 16, 16)]
    for group in (text, text[::-1], (text[:10]*4)[:32], packed,
                  packed[:-1] + [boundary["boundary-17"]], (packed + [boundary["boundary-128"]])*4):
        response = request(route, dict(model=MODEL, input=[v for v,_ in group]), token)
        assert [e["embedding"] for e in response["data"]] == [v for _,v in group]
    request(route, dict(model=MODEL, input=["valid", " word"*8192]), token, 400)
    compare(results[0])
    print("Passed parity, concurrent replay, ordered batch and rejection checks.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-port", type=int, default=11434)
    parser.add_argument("--cli", type=Path, default=ROOT / "metal")
    args = parser.parse_args()
    key = secrets.token_hex(32)
    server = subprocess.Popen([args.cli.resolve(), "serve", "--embeddings-only", "--port", "0"],
                              env=dict(os.environ, METALENGINE_KEY=key), stderr=subprocess.PIPE, text=True)
    try:
        match = re.search(r"http://127\.0\.0\.1:\d+", server.stderr.readline())
        if not match:
            raise RuntimeError("Could not start MetalEngine")
        check_modes(args.cli.resolve(), match.group() + "/v1/embeddings", key)
        check(match.group(), key, f"http://127.0.0.1:{args.ollama_port}")
    finally:
        server.terminate()
        server.wait(timeout=10)

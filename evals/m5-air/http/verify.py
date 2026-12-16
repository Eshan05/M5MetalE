"""Exercise the release CLI through real sockets. Only synthetic fixtures leave the client."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
import wave

root = Path(__file__).resolve().parents[3]
fixtures = root / "evals/m5-air/repro/fixtures"
cli = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "metal"
model = "lfm3-omni:latest"
clock = time.perf_counter


def check(ok, message):
    if not ok:
        raise ValueError(message)


def file(name):
    return base64.b64encode((fixtures / name).read_bytes()).decode()


@contextmanager
def serve(*flags):
    key = secrets.token_hex(32)
    proc = subprocess.Popen([cli, "serve", "--port", "0", *flags], env={**os.environ, "METALENGINE_KEY": key},
                            stderr=subprocess.PIPE, text=True)
    try:
        url = proc.stderr.readline().strip().split(" · ")[-1]
        check(url.startswith("http://127.0.0.1:") and url.endswith("/v1"), "Failed to launch: " + url)
        port = int(url.rsplit(":", 1)[1].split("/")[0])

        def connect(path, payload=None, auth=key, origin=False):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            headers = {"Authorization": "Bearer " + auth, "Content-Type": "application/json"}
            if origin:
                headers["Origin"] = "https://example.com"
            data = None if payload is None else json.dumps(dict(model=model, **payload))
            conn.request("GET" if data is None else "POST", "/v1/" + path, data, headers)
            return conn

        def call(path, payload=None, code=200, auth=key, origin=False):
            response = connect(path, payload, auth, origin).getresponse()
            if response.status != code:
                raise RuntimeError((path, response.status, response.read()[:160]))
            if response.getheader("Content-Type") == "text/event-stream":
                return response
            with response:
                return response.read() if response.getheader("Content-Type") == "audio/wav" else json.load(response)
        call.connect = connect
        yield call
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        if proc.returncode not in (0, 130):
            print(proc.stderr.read()[-1000:], file=sys.stderr)
        proc.stderr.close()


def chat(prompt, limit=96, stream=False):
    return dict(messages=[dict(role="user", content=prompt)], max_tokens=limit, stream=stream,
                stream_options=dict(include_usage=True))


def text(result):
    return result["choices"][0]["message"]["content"]


def wait_for(api, pred):
    deadline = clock() + 8
    while clock() < deadline:
        status = api("status")
        if pred(status):
            return status
        time.sleep(.01)
    raise RuntimeError(("queue state timeout", status))


def run(api, prompt, limit=96, signal=None, barrier=None):
    if barrier:
        barrier.wait(timeout=10)
    start = clock()
    times, parts, usage = [], [], None
    with api("chat/completions", chat(prompt, limit, True)) as response:
        done = False
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "usage" in event:
                usage = event["usage"]
            elif event["choices"]:
                part = event["choices"][0]["delta"].get("content")
                if part:
                    parts.append(part)
                    times.append(clock())
                    if signal:
                        signal.set()
    end = clock()
    check(done and times and usage and usage["completion_tokens"] <= limit, "truncated stream")
    gaps = sorted((b-a)*1000 for a,b in zip(times, times[1:])) or [0]
    return dict(tokens=usage["completion_tokens"], first_ms=round((times[0]-start)*1000,2),
                total_ms=round((end-start)*1000,2), p95_ms=round(gaps[math.ceil(len(gaps)*.95)-1],2),
                max_ms=round(max(gaps),2), digest=hashlib.sha256("".join(parts).encode()).hexdigest())


prompts = ["Write 600 words about " + topic + "." for topic in
           ("the history of astronomy", "underwater robotics", "piano music", "compiler optimization")]
long_prompt = " record" * 4608 + "\nWhat word repeats? Just one word."


def trials(api, pool, arm, rounds):
    run(api, "What is a clock?", 8)
    records = []
    for i in range(rounds):
        gate = threading.Barrier(5)
        futures = [pool.submit(run, api, p, 96, None, gate) for p in prompts]
        start = clock()
        gate.wait(timeout=10)
        if arm == "continuous":
            wait_for(api, lambda s:s["decoding"] == 4)
        rows = [f.result() for f in futures]
        duration = clock()-start
        print(json.dumps(dict(arm=arm, case="four", trial=i, rows=rows,
                              seconds=duration, burst_tok_s=round(sum(r["tokens"] for r in rows)/duration,2))), flush=True)
        signal = threading.Event()
        first = pool.submit(run, api, prompts[0], 128, signal)
        check(signal.wait(8), "first client did not stream")
        second = pool.submit(run, api, long_prompt, 16)
        if arm == "continuous":
            wait_for(api, lambda s:s["decoding"] and s["prefilling"])
        pair = [first.result(),second.result()]
        print(json.dumps(dict(arm=arm, case="late", trial=i, rows=pair)), flush=True)
        records.append([(r["tokens"],r["digest"]) for r in rows+pair])
    return records


def native(api, pool):
    api("status", auth="no", code=401)
    api("status", origin=True, code=401)
    api("chat/completions", chat(" word"*33000), code=400)
    api("media", dict(image="/etc/hosts",prompt="Read"), code=400)
    api("media", dict(image="AAAA",prompt="Read"), auth="wrong", code=401)
    api("media", dict(image=file("shapes-512.png"),prompt="Read",frames=2), code=400)
    api("audio/transcriptions", dict(wave=base64.b64encode(b"RIFF0000WAVE").decode()), code=400)
    api("audio/speech", dict(input="Hello",voice="invalid"), code=400)
    api("documents", dict(question="Q",document=42), code=400)
    q = dict(image=file("shapes-512.png"), prompt="What color is the square? Answer with only the color.")
    cancelled = api("status")["cancelled"]
    with api("chat/completions", chat(prompts[0], 1024, True)) as response:
        check(b"assistant" in response.readline(), "missing stream start")
        media = pool.submit(api, "media", q)
        check("blue" in text(media.result()).lower(), "image response")
        check(api("status")["decoding"] == 1, "text stalled or terminated")
    wait_for(api, lambda s:s["cancelled"] >= cancelled + 1 and not s["decoding"])
    movie = dict(video=file("red-blue.mp4"),prompt="What color is the background at the end of this video? Answer with only the color.")
    check(text(api("media", movie)).lower() == "blue", "native video order")
    # Retain both phrasings. The existing two-still CLI answers Red to the second.
    for case in json.loads((fixtures.parent/"cases/video.json").read_text()):
        sampled = dict(video=file(case["video"]), prompt=case["prompt"], frames=2, max_tokens=case["limit"])
        expected = case["video"][:-4].split("-")[int("end of" in case["prompt"])]
        check(text(api("media", sampled)).lower() == expected, "sampled video fixture")
    variant = text(api("media", dict(movie, frames=2)))
    print(json.dumps(dict(case="two_still_alternate_wording", expected="Blue", actual=variant)), flush=True)
    mixed = api("media", dict(image=file("invoice.png"),wave=file("spoken-amount.wav"),
                             prompt="Answer the spoken question about the image."))
    check("324" in text(mixed), "spoken question")
    transcript = api("audio/transcriptions", dict(wave=file("fox396.wav")))["text"]
    check("quick brown fox" in transcript.lower(), "transcript")
    check(api("audio/transcriptions", dict(wave=file("silence.wav")))["text"] == "NO SPEECH", "silence")
    doc = api("documents", dict(document="Package: hydra-core",question="What is the package name?"))
    check("hydra-core" in doc["text"] and doc["evidence"], "grounding")
    check(api("read-digits", dict(image=file("code768.png")))["text"] in ("7352","UNKNOWN"), "unsupported digits")
    with wave.open(io.BytesIO(api("audio/speech", dict(input="The library closes at six today."))),"rb") as audio:
        check(audio.getparams()[:3] == (1,2,24000) and audio.getnframes() > 2400, "invalid waveform")
    # Cancel a partial prefill and an active stream. Other sockets keep their own replies.
    with api("chat/completions", chat(" log"*12000, 32, True)) as long:
        long.readline()
        wait_for(api, lambda s:s["prefilling"] == 1)
    wait_for(api, lambda s:s["cancelled"] >= cancelled + 2 and s["prefilling"] == 0)
    with api("chat/completions", chat(prompts[0], 2048, True)) as one, \
         api("chat/completions", chat(prompts[1], 2048, True)) as two, \
         api("chat/completions", chat(prompts[2], 2048, True)) as three, \
         api("chat/completions", chat(prompts[3], 2048, True)) as four:
        wait_for(api, lambda s:s["decoding"]==4)
        future = pool.submit(api, "chat/completions", chat("What is two plus three? Just one digit.", 8))
        wait_for(api, lambda s:s["queued"]==1)
        two.close()
        check("5" in text(future.result()), "queue refill")
    wait_for(api, lambda s:not any(s[k] for k in ("decoding","preparing","prefilling","queued")))
    print(json.dumps(dict(case="native", **api("status"))), flush=True)


def pressure(api, pool):
    # Queue clients before waiting on headers, then disconnect the last FIFO entry.
    with ExitStack() as stack:
        for prompt in prompts:
            response = stack.enter_context(api("chat/completions", chat(prompt, 2048, True)))
            response.readline()
        wait_for(api, lambda s:s["decoding"] == 4)
        for i in range(16):
            conn = api.connect("chat/completions", chat(f"Queued request {i}", 128, True))
            stack.callback(conn.close)
            wait_for(api, lambda s:s["queued"] == i + 1)
        api("chat/completions", chat("overflow"), code=429)
        conn.close()
        wait_for(api, lambda s:s["queued"] == 15)
    wait_for(api, lambda s:not sum(s[k] for k in ("decoding","prefilling","queued","preparing")))
    speech = pool.submit(api, "audio/speech", dict(input="The library at the corner opens at nine tomorrow morning.",
                                                  voice="male", sentence_groups=True))
    reply = api("chat/completions", chat("What is 2+2? Give just the digit.", 10))
    check("4" in text(reply) and speech.result()[:4] == b"RIFF", "speech and chat")
    with api("media", dict(image=file("shapes-512.png"),prompt="What color is the square?",stream=True)) as response:
        check(b"data: [DONE]" in response.read(), "media stream truncated")
    with ExitStack() as stack:
        for prompt in (" word"*10000, " book"*9000):
            conn = api.connect("chat/completions", chat(prompt,32,True))
            stack.callback(conn.close)
        wait_for(api, lambda s:s["prefilling"] == 2)
        reply = api("chat/completions", chat("What is 5+2? Give just the digit.",10))
        check("7" in text(reply) and api("status")["prefilling"] == 2, "short request starved")
    wait_for(api, lambda s:not (s["prefilling"] or s["decoding"] or s["queued"]))


if __name__ == "__main__":
    rounds = int(sys.argv[2]) if len(sys.argv)>2 else 1
    with ThreadPoolExecutor(max_workers=5) as pool:
        with serve("--serial") as api:
            api("status",code=404)
            controls = trials(api,pool,"serial",rounds)
        with serve() as api:
            measured = trials(api,pool,"continuous",rounds)
            check(controls == measured, "changed answer or generation count")
            pressure(api,pool)
            native(api,pool)

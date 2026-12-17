"""Check the local Codex/OpenCode service on real media. No client login or microphone."""
import argparse
import base64
import http.client
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
import serve

FIXTURES = ROOT / "evals/m5-air/repro/fixtures"


def ask(server, label, parts, scope, *, codex=True, history=False):
    if codex:
        route = "/v1/responses"
        headers = {"Authorization": "Bearer " + server.key}
        if scope:
            headers["thread-id"] = scope
        body = dict(model="lfm3-omni", stream=True, max_output_tokens=32,
                    input=parts if history else [dict(role="user", content=parts)])
    else:
        route = f"/v1beta/models/{serve.MODEL}:streamGenerateContent?alt=sse"
        headers = {"x-goog-api-key": server.key}
        if scope:
            headers["x-opencode-session-id"] = scope
        body = dict(contents=[dict(role="user", parts=parts)], generationConfig=dict(maxOutputTokens=32))
    raw = json.dumps(body)
    client = http.client.HTTPConnection(*server.server_address, timeout=90)
    start = time.monotonic()
    first = None
    text = []
    usage = None
    try:
        client.request("POST", route, raw, headers)
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError((response.status, response.read()[:160]))
        for line in response:
            if not line.startswith(b"data: "):
                continue
            e = json.loads(line[6:])
            if codex:
                if e["type"] == "response.output_text.delta":
                    text.append(e["delta"])
                if e["type"] == "response.completed":
                    u = e["response"]["usage"]
                    usage = u["input_tokens"], u["input_tokens_details"]["cached_tokens"]
            else:
                text.extend(p["text"] for p in e["candidates"][0]["content"]["parts"])
                if "usageMetadata" in e and e["candidates"][0]["finishReason"] == "STOP":
                    u = e["usageMetadata"]
                    usage = u["promptTokenCount"], u["cachedContentTokenCount"]
            if first is None and text:
                first = time.monotonic()
    finally:
        client.close()
    if not usage or not first or not "".join(text).strip():
        raise RuntimeError(f"{label}: missing complete response")
    print(f"{label}: {usage[1]}/{usage[0]} reused, {(first-start)*1000:.1f} ms to first text", flush=True)
    return usage[1], "".join(text)


def conversation(server):
    """Mimic T3 replaying an earlier recording and sending a new question."""
    def voice(index, name):
        data = (FIXTURES / name).read_bytes()
        path = f"/example/{index}-abcd-wav.wav"
        card = (f'[File: Voice; ref=file_{index}]\n<t3_context version="1">\n'
                f'<context kind="file" id="file_{index}">\nname: recording-{index}.wav\nmimeType: audio/wav\n'
                f'sizeBytes: {len(data)}\nattachmentId: {index}-abcd-wav\n</context>\n</t3_context>\n'
                f'[Attached file "recording-{index}.wav" is saved at: {path}]')
        return dict(role="user", content=[
            dict(type="input_text", text=card),
            dict(type="input_text", text=f'<audio name=[Audio #1] path="{path}">'),
            dict(type="input_audio", audio_url="data:audio/wav;base64," + base64.b64encode(data).decode()),
            dict(type="input_text", text="</audio>")])

    # All filler is synthetic and constant. Account for the real first answer
    # when comparing the new turn with a private, fully recomputed reference.
    context = dict(role="developer", content="Reference:" + " item" * 20992 +
                   "\nTranscribe the newest recording verbatim. Only output the transcript.")
    initial = [context, voice(1, "fox396.wav")]
    ask(server, "warmup", [dict(type="input_text", text="Say OK")], None)
    hit, answer = ask(server, "initial", initial, "long", history=True)
    follow = initial + [dict(role="assistant", content=answer), voice(2, "negation.wav")]
    reused, actual = ask(server, "new voice", follow, "long", history=True)
    fresh, expected = ask(server, "fresh follow-up", follow, None, history=True)
    if hit or fresh or reused < 20480 or actual != expected:
        raise RuntimeError("Unexpected hit or changed answer on a long follow-up")
    print("Both paths returned:", actual)


def check(server):
    length = 1024
    def audio(name):
        data = base64.b64encode((FIXTURES / name).read_bytes()).decode()
        return dict(type="input_audio", input_audio=dict(format="wav", data=data))

    def text(value):
        return dict(type="input_text", text=value)

    def expect(label, parts, scope, hit, expected=None, **kwargs):
        reused, answer = ask(server, label, parts, scope, **kwargs)
        if reused != hit or (expected is not None and answer != expected):
            raise RuntimeError(f"{label}: expected {hit} reused and {expected!r}, got {reused} and {answer!r}")
        return answer

    front = text("Context:" + " item" * length)
    tail = text(" record" * 570 + "\nTranscribe the recording. Output only the transcript.")
    clip = [front, audio("fox396.wav"), tail]
    # Reference uses the private session path with the worker already loaded.
    ask(server, "warmup", [text("Say OK")], None)
    baseline = expect("fresh", clip, None, 0)
    first = length // 512 * 512
    expect("populate", clip, "a", 0, baseline)
    expect("repeat", clip, "a", first + 512, baseline)
    expect("separate thread", clip, "b", 0, baseline)
    # Preserve the WAV header, length and model placeholder IDs.
    edited = bytearray((FIXTURES / "fox396.wav").read_bytes())
    edited[-32000:] = bytes(32000)
    edit = [front, dict(type="input_audio", input_audio=dict(
        format="wav", data=base64.b64encode(edited).decode())), tail]
    alt = expect("changed audio reference", edit, None, 0)
    expect("changed audio", edit, "b", first, alt)
    expect("early edit", [text("New prefix"), *clip], "b", 0)

    def media(name):
        mime = "image/png" if name.endswith(".png") else "video/mp4"
        return dict(inlineData=dict(mimeType=mime, data=base64.b64encode((FIXTURES / name).read_bytes()).decode()))

    for name, alternate, question in [
            ("shapes-512.png", "invoice.png", "What color is the square? One word."),
            ("red-blue.mp4", "blue-red.mp4", "What color is the background at the end? One word.")]:
        parts = [media(name), dict(text=" item" * 540 + "\n" + question)]
        base = expect(name, parts, "a", 0, codex=False)
        n, answer = ask(server, "repeat " + name, parts, "a", codex=False)
        if n < 512 or answer != base:
            raise RuntimeError(f"Missed or incorrect {name} reuse")
        changed = [media(alternate), parts[1]]
        ref = expect("fresh " + alternate, changed, None, 0, codex=False)
        expect("changed " + alternate, changed, "a", 0, ref, codex=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true", help="Exercise a roughly 21K-token leading context")
    args = parser.parse_args()
    with serve.Server(worker=serve.Worker("--chat-media")) as service:
        threading.Thread(target=service.serve_forever, daemon=True).start()
        try:
            if args.long:
                conversation(service)
            else:
                check(service)
        finally:
            service.shutdown()

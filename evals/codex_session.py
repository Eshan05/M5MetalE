"""Optional Codex app-server regression with an isolated home and real Metal worker."""
from pathlib import Path
import argparse
import json
import os
import queue
import secrets
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
import codex_local
import serve


def voice(work, index, words):
    # Use the T3 file card plus the Codex localAudio item, just like a mic turn.
    audio = work / f"{index}-abcd-wav.wav"
    source = audio.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Samantha", "-o", source, words], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", source, audio], check=True)
    card = (f'[File: Voice; ref=file_{index}]\n\n<t3_context version="1">\n'
            f'<context kind="file" id="file_{index}">\nname: recording-{index}.wav\n'
            f'mimeType: audio/wav\nsizeBytes: {audio.stat().st_size}\nattachmentId: {audio.stem}\n'
            f'</context>\n</t3_context>\n\n[Attached file "recording-{index}.wav" is saved at: {audio}]')
    return card, [dict(type="localAudio", path=str(audio))]


def check(process, work, voice_prefix):
    messages = queue.Queue()

    def collect():
        for line in process.stdout:
            messages.put(json.loads(line))
        messages.put(None)

    threading.Thread(target=collect, daemon=True).start()

    def send(data):
        process.stdin.write(json.dumps(data).encode() + b"\n")
        process.stdin.flush()

    def receive(until):
        event = messages.get(timeout=max(0, until - time.monotonic()))
        if not event:
            raise RuntimeError("Codex stopped")
        if "error" in event or event.get("method") == "error":
            raise RuntimeError(str(event)[:500])
        if "id" in event and "method" in event:
            raise RuntimeError("Unexpected Codex approval or input request")
        return event

    def rpc(i, method, **params):
        send(dict(id=i, method=method, params=params))
        deadline = time.monotonic() + 25
        while True:
            event = receive(deadline)
            if event.get("id") == i:
                return event["result"]

    rpc(1, "initialize", clientInfo=dict(name="metalengine_check", version="1"),
        capabilities=dict(experimentalApi=True))
    send(dict(method="initialized", params={}))
    models = rpc(2, "model/list")["data"]
    if not any(m["model"] == codex_local.SLUG and "audio" in m["inputModalities"] for m in models):
        raise RuntimeError("Local audio capability missing")
    session = rpc(3, "thread/start", ephemeral=True, cwd=str(work), sandbox="read-only", approvalPolicy="never")
    if session["modelProvider"] != "metalengine" or session["model"] != codex_local.SLUG:
        raise RuntimeError("Wrong provider")
    fixtures = ROOT / "evals/m5-air/repro/fixtures"
    if voice_prefix:
        cases = [
            ("Transcribe this recording exactly, only the transcript.",
             [dict(type="localAudio", path=str(fixtures / name))], target)
            for name, target in [("fox396.wav", "The quick brown fox jumps over the lazy dog."),
                                 ("negation.wav", "Do not reset the east valve. Close the west valve after sunset.")]
        ]
    else:
        identifier = "MAPLE-" + str(100 + secrets.randbelow(900))
        (work / "inventory.txt").write_text(f"The project identifier is {identifier}.")
        cases = [
            ("Transcribe the recording. Output only the transcript.",
             [dict(type="localAudio", path=str(fixtures / "fox396.wav"))], "quick brown fox jumps over the lazy dog"),
            ("Use cat to read inventory.txt and return the project identifier.", [], identifier),
            ("What is the amount for the Thermal probe?",
             [dict(type="localImage", path=str(fixtures / "invoice.png"))], "324"),
            ("What was the project identifier from earlier? Answer from conversation history.", [], identifier),
        ]
        spoken = [
            ("What is the capital of Japan? Answer with just the city name.", "Tokyo"),
            ("What is the capital of France? Answer with just the city name.", "Paris"),
            ("What was the first city you mentioned? Give just its name.", "Tokyo"),
        ]
        cases.extend((*voice(work, i, words), target) for i, (words, target) in enumerate(spoken))
    for index, (prompt, media, target) in enumerate(cases):
        if index == 5:
            rpc(20, "thread/compact/start", threadId=session["thread"]["id"])
            compacted = False
            limit = time.monotonic() + 90
            while True:
                event = receive(limit)
                if event.get("method") == "item/completed":
                    compacted |= event["params"]["item"]["type"] == "contextCompaction"
                if event.get("method") == "turn/completed":
                    if not compacted or event["params"]["turn"]["status"] != "completed":
                        raise RuntimeError("Codex compaction failed")
                    break
        rpc(index + 4, "turn/start", threadId=session["thread"]["id"],
            input=[dict(type="text", text=prompt), *media])
        deadline = time.monotonic() + 75
        cached = None
        read = False
        answer = ""
        while True:
            event = receive(deadline)
            if voice_prefix and event.get("method") == "thread/tokenUsage/updated":
                cached = event["params"]["tokenUsage"]["last"]["cachedInputTokens"]
            if event.get("method") == "item/completed":
                item = event["params"]["item"]
                if item["type"] == "agentMessage":
                    answer = item["text"]
                if item["type"] == "commandExecution":
                    if voice_prefix or index != 1:
                        raise RuntimeError("Unexpected shell command")
                    read |= item["status"] == "completed" and identifier in (item.get("aggregatedOutput") or "")
            if event.get("method") == "turn/completed":
                if event["params"]["turn"]["status"] != "completed":
                    raise RuntimeError("Turn failed")
                break
        passed = target.lower() in answer.lower()
        if voice_prefix:
            if cached is None or (cached != 0 if index == 0 else cached < 512):
                raise RuntimeError(f"Unexpected voice reuse on turn {index+1}: {cached}")
            print(f"Reused {cached} input tokens", flush=True)
        if index >= 4 or voice_prefix:
            passed = answer.casefold().strip(" .!\n*") == target.casefold().strip(" .!\n*")
        if not passed or (not voice_prefix and index == 1 and not read):
            raise RuntimeError(f"Turn {index+1} failed: {answer[:160]}, verified read={read}")
        print(f"Turn {index+1} passed: {answer[:100]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice-prefix", action="store_true", help="Check two recordings and Codex cache usage")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="metale-codex-test-") as tmp, serve.Server(
            worker=serve.Worker("--chat-media")) as server:
        root = Path(tmp).resolve()
        work = root / "work"
        work.mkdir()
        key = root / "key"
        key.write_text(server.key)
        key.chmod(0o600)
        home = root / "profile"
        codex_local.setup(home, server.url, key)
        env = {k: os.environ[k] for k in ("PATH", "USER", "LANG", "TMPDIR") if k in os.environ}
        env.update(HOME=str(root), CODEX_HOME=str(home))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with subprocess.Popen(["codex", "app-server", "--listen", "stdio://"], cwd=work,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as process:
                try:
                    check(process, work, args.voice_prefix)
                finally:
                    process.stdin.close()
                    try:
                        process.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        process.terminate()
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()

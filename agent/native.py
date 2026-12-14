"""Authenticated loopback extensions. Paths and executable arguments are server-owned."""
import base64
import json
from pathlib import Path
import select
import subprocess
import tempfile
import time

from batching import Busy
from protocol import compact, require

MEDIA = "/v1/media"
TRANSCRIBE = "/v1/audio/transcriptions"
SPEECH = "/v1/audio/speech"
DOCUMENTS = "/v1/documents"
DIGITS = "/v1/read-digits"
LIMITS = {MEDIA: 32 << 20, TRANSCRIBE: 12 << 20, SPEECH: 16384,
          DOCUMENTS: 8 << 20, DIGITS: 12 << 20}


def upload(directory, kind, encoded):
    require(isinstance(encoded, str) and encoded.isascii(), "Expected base64 media")
    data = base64.b64decode(encoded, validate=True)
    if kind == "image":
        require(data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")), "Expected a PNG or JPEG")
        ext = "png" if data[0] == 137 else "jpg"
    elif kind == "wave":
        require(data[:4] == b"RIFF" and data[8:12] == b"WAVE", "Expected a WAV recording")
        ext = "wav"
    else:
        require(data[4:8] == b"ftyp", "Expected an MP4 or MOV")
        ext = "mp4"
    path = directory / (kind + "." + ext)
    path.write_bytes(data)
    return str(path)


def media_request(body, directory, transcribe):
    if transcribe:
        require(body.keys() <= {"model", "wave"} and "wave" in body, "Expected one base64 WAV")
        prompt, limit = "Transcribe the audio. Output only the transcript.", 128
    else:
        require(body.keys() <= {"model", "prompt", "max_tokens", "wave", "image", "video",
                                "frames", "soundtrack", "stream", "stream_options"}, "Unknown media option")
        prompt, limit = body["prompt"], body.get("max_tokens", 64)
        require(isinstance(prompt, str) and prompt.strip() and len(prompt.encode()) <= 32768, "Invalid prompt")
        require(type(limit) is int and 1 <= limit <= 1024, "Expected 1–1024 tokens")
    keys = body.keys() & {"image", "wave", "video"}
    require(keys and not {"image", "video"} <= keys, "Expected one visual input or WAV")
    media = dict(prompt=prompt, limit=limit)
    if "frames" in body:
        require("video" in keys and type(body["frames"]) is int and 2 <= body["frames"] <= 4,
                "Expected 2–4 sampled video frames")
        media["frames"] = body["frames"]
    if "soundtrack" in body:
        require("video" in keys and type(body["soundtrack"]) is bool
                and not ("frames" in body and body["soundtrack"]), "Invalid soundtrack mode")
        media["soundtrack"] = body["soundtrack"]
    for key in keys:
        media[key] = upload(directory, key, body[key])
    return dict(media=media, transcribe=transcribe)


def run_native(handler, binary, args, payload=b""):
    # These single-purpose decoders cannot share the continuous text KV pool.
    # Bound their lifetime and stop work if the requesting socket disappears.
    with subprocess.Popen([binary, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as proc:
        deadline = time.monotonic() + 120
        try:
            while True:
                try:
                    data, _ = proc.communicate(payload, timeout=.1)
                    break
                except subprocess.TimeoutExpired:
                    payload = None
                    if handler.server.closing.is_set() or select.select([handler.connection], [], [], 0)[0]:
                        raise ConnectionAbortedError()
                    if time.monotonic() > deadline:
                        raise TimeoutError()
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode < 0:
            raise RuntimeError("Native worker stopped")
        require(proc.returncode == 0, "Native request could not be processed")
        return data


def handle(handler, body, binary):
    route = handler.path
    with tempfile.TemporaryDirectory(dir=handler.server.scratch.name) as tmp:
        directory = Path(tmp)
        if route in (MEDIA, TRANSCRIBE):
            transcribe = route == TRANSCRIBE
            job = media_request(body, directory, transcribe)
            with handler.server.worker.turn(job, handler.connection) as lines:
                return handler.complete(body, {}, lines, transcription=transcribe)
        if not handler.server.auxiliary.acquire(blocking=False):
            raise Busy()
        try:
            if route == DOCUMENTS:
                require(body.keys() <= {"model", "document", "question", "max_tokens"}
                        and isinstance(body["document"], str) and isinstance(body["question"], str),
                        "Expected document and question")
                obj = dict(document=body["document"], question=body["question"], limit=body.get("max_tokens", 256))
                return handler.reply(200, json.loads(run_native(handler, binary, ["--documents"],
                                                                (compact(obj) + "\n").encode())))
            if route == DIGITS:
                require(body.keys() == {"model", "image"}, "Expected an image")
                path = upload(directory, "image", body["image"])
                result = run_native(handler, binary, ["--read-digits", path])
                return handler.reply(200, dict(text=result.decode().strip()))
            require(route == SPEECH and body.keys() <= {"model", "input", "voice", "seed", "response_format",
                                                       "sentence_groups"}, "Unknown speech option")
            text = body["input"]
            require(isinstance(text, str) and text.strip() and len(text.encode()) <= 2048, "Invalid speech input")
            seed, voice = body.get("seed", 42), body.get("voice", "female")
            require(type(seed) is int and 0 <= seed < 2**64 and voice in ("female", "male")
                    and body.get("response_format", "wav") == "wav"
                    and type(body.get("sentence_groups", False)) is bool, "Invalid speech options")
            dest = directory / "speech.wav"
            args = ["--http-speech", voice, str(dest), str(seed)]
            if body.get("sentence_groups"):
                args.append("--sentence-groups")
            run_native(handler, binary, args, text.encode())
            wave = dest.read_bytes()
        finally:
            handler.server.auxiliary.release()
    handler.send_response(200)
    handler.send_header("Content-Type", "audio/wav")
    handler.send_header("Content-Length", str(len(wave)))
    handler.end_headers()
    handler.wfile.write(wave)

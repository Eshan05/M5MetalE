#!/usr/bin/env python3
"""Per-session OpenCode 2 provider for the local Metal LFM3 worker."""
import argparse
import contextlib
import hmac
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import secrets
import select
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import native
from batching import BatchWorker, Busy
from protocol import Decoder, compact, render, require

MODEL = "lfm3-omni:latest"
WORKER = Path(__file__).resolve().parents[1] / ".build/release/lfm3-check"


def provider(url):
    return dict(name="MetalEngine", env=["METALENGINE_KEY"],
                package="@opencode/ai/providers/openai-compatible",
                settings=dict(baseURL=url + "/v1"),
                models={"omni": dict(modelID=MODEL, name="LFM3 Omni · Metal",
                                     limit=dict(context=32768, output=2048),
                                     capabilities=dict(tools=True, input=["text"], output=["text"],
                                                       temperature=False))})


class Worker:
    def __init__(self, *flags):
        self.flags = flags
        self.lock = threading.Lock()
        self.proc = None

    def start(self):
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            self.proc = subprocess.Popen([WORKER, "--agent-worker", *self.flags], bufsize=0,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            if self.proc.stdout.readline() != b"ready\n":
                self.close()
                raise RuntimeError("Metal worker failed to start")

    def close(self):
        if self.proc is not None:
            p, self.proc = self.proc, None
            p.stdin.close()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait()
            p.stdout.close()

    @contextlib.contextmanager
    def turn(self, request, client=None):
        if not self.lock.acquire(timeout=90):
            raise TimeoutError("Metal worker busy")
        try:
            self.start()
            p = self.proc
            remaining = memoryview((compact(request) + "\n").encode())
            while remaining:
                remaining = remaining[p.stdin.write(remaining):]
            finished = False

            def lines():
                nonlocal finished
                while True:
                    ready, _, _ = select.select([client, p.stdout] if client else [p.stdout], [], [], 120)
                    if not ready:
                        raise TimeoutError("Metal worker stalled")
                    if client in ready:
                        raise ConnectionAbortedError()
                    raw = p.stdout.readline()
                    if not raw:
                        raise RuntimeError("Worker stopped")
                    line = raw.decode().rstrip("\n")
                    finished = line.startswith(("done ", "error "))
                    yield line
                    if finished:
                        return
            try:
                yield lines()
            finally:
                # Drain the cancelled response before handing this pipe to anyone else.
                if not finished and p.poll() is None:
                    p.stdin.write(b"\n")
                    while select.select([p.stdout], [], [], 5)[0]:
                        data = p.stdout.readline()
                        if not data or data.startswith((b"done ", b"error ")):
                            break
                    else:
                        self.close()
        finally:
            self.lock.release()


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, port=0, worker=None):
        super().__init__(("127.0.0.1", port), Chat)
        self.url = "http://127.0.0.1:" + str(self.server_address[1])
        self.key = secrets.token_hex(32)
        self.worker = worker or Worker()
        self.closing = threading.Event()
        self.auxiliary = threading.BoundedSemaphore(1)
        self.uploads = threading.BoundedSemaphore(4)
        self.scratch = tempfile.TemporaryDirectory(prefix="metale-http-") if isinstance(self.worker, BatchWorker) else None

    def server_close(self):
        self.closing.set()
        super().server_close()
        self.worker.close()
        if self.scratch:
            self.scratch.cleanup()


class Chat(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass  # No prompts, headers or client paths in logs.

    def authorized(self):
        value = self.headers.get("Authorization", "")
        return not self.headers.get("Origin") and value.isascii() and hmac.compare_digest(
            value, "Bearer " + self.server.key)

    def reply(self, code, data):
        raw = compact(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def fail(self, code, reason):
        self.reply(code, {"error": {"message": reason, "type": "invalid_request_error" if code < 500 else "server_error"}})

    def do_GET(self):
        if not self.authorized():
            return self.fail(401, "Session key required")
        if self.path == "/v1/status" and isinstance(self.server.worker, BatchWorker):
            return self.reply(200, self.server.worker.status())
        if self.path != "/v1/models":
            return self.fail(404, "Unknown endpoint")
        self.reply(200, dict(object="list", data=[dict(id=MODEL, object="model", owned_by="local", created=0)]))

    def sse(self, data):
        self.wfile.write(("data: " + compact(data) + "\n\n").encode())

    def do_POST(self):
        self.streaming = False
        if not self.authorized():
            return self.fail(401, "Session key required")
        extension = self.path in native.LIMITS and isinstance(self.server.worker, BatchWorker)
        if not extension and self.path != "/v1/chat/completions":
            return self.fail(404, "Unknown endpoint")
        if extension and not self.server.uploads.acquire(blocking=False):
            return self.fail(429, "Media slots busy")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            require(0 < length <= native.LIMITS.get(self.path, 2**20)
                    and len(self.headers.get_all("Content-Length", [])) == 1
                    and not self.headers.get("Transfer-Encoding"), "Expected bounded JSON body")
            body = json.loads(self.rfile.read(length))
            require(isinstance(body, dict) and body["model"] == MODEL, "Unknown model")
            require(type(body.get("stream", False)) is bool and isinstance(body.get("stream_options", {}), dict),
                    "Invalid stream options")
            if extension:
                return native.handle(self, body, WORKER)
            request, tools = render(body)
            require(all(isinstance(s, str) or type(s) is int for s in request["pieces"]), "Invalid text")
            compact(request).encode()
            with self.server.worker.turn(request, self.connection) as lines:
                self.complete(body, tools, lines)
        except Busy:
            self.fail(429, "Worker queue full")
        except ConnectionError:
            return
        except (ValueError, AttributeError, KeyError, TypeError, RecursionError) as error:
            reason = str(error) if type(error) is ValueError else "Invalid completion request or tool arguments"
            if self.streaming:
                self.sse({"error": {"message": reason, "type": "invalid_response_error"}})
            else:
                self.fail(400, reason)
        except (OSError, RuntimeError) as error:
            print("Worker error:", type(error).__name__, file=sys.stderr, flush=True)
            if self.streaming:
                self.sse({"error": {"message": "Worker error", "type": "server_error"}})
            else:
                self.fail(503, "Worker unavailable")

        finally:
            if extension:
                self.server.uploads.release()

    def complete(self, body, tools, lines, transcription=False):
        start = next(lines)
        if start == "error media":
            return self.fail(400, "Invalid or unsupported media")
        if start == "error context":
            return self.fail(400, "Prompt exceeds the 32768-token context")
        _, count, cached = start.split()
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, model=MODEL, created=int(time.time()))
        decoder = Decoder(tools)
        parts = []

        def chunk(delta, finish=None):
            self.sse(dict(meta, object="chat.completion.chunk",
                          choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.streaming = True
            chunk(dict(role="assistant"))
        for line in lines:
            if line.startswith("done "):
                _, reason, generated = line.split()
                break
            text = decoder.push(line)
            if text:
                parts.append(text)
                if self.streaming:
                    chunk(dict(content=text))
        if transcription:
            return self.reply(200, dict(text="".join(parts)))
        require(decoder.state == "text" or reason == "length", "Incomplete tool call")
        # Never hand partial arguments to a client, even at the generation cap.
        calls = decoder.calls if reason == "stop" else []
        if calls:
            reason = "tool_calls"
        usage = dict(prompt_tokens=int(count), completion_tokens=int(generated),
                     total_tokens=int(count) + int(generated),
                     prompt_tokens_details={"cached_tokens": int(cached)})
        if self.streaming:
            for index, call in enumerate(calls):
                chunk(dict(tool_calls=[dict(call, index=index)]))
            chunk({}, reason)
            if (body.get("stream_options") or {}).get("include_usage"):
                self.sse(dict(meta, object="chat.completion.chunk", choices=[], usage=usage))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            message = dict(role="assistant", content="".join(parts))
            if calls:
                message.update(tool_calls=calls)
            self.reply(200, dict(meta, object="chat.completion", usage=usage,
                                 choices=[dict(index=0, message=message, finish_reason=reason)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("args", nargs=argparse.REMAINDER, help="OpenCode arguments after --")
    args = parser.parse_args().args
    if args[:1] == ["--"]:
        args = args[1:]
    config = json.loads(os.environ.get("OPENCODE_CONFIG_CONTENT") or "{}")
    with Server() as server:
        config.setdefault("providers", {})["local-metal"] = provider(server.url)
        config["model"] = "local-metal/omni"
        server.worker.start()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            env = dict(os.environ, METALENGINE_KEY=server.key, OPENCODE_CONFIG_CONTENT=compact(config))
            return subprocess.call(["opencode", "--standalone", *args], env=env)
        finally:
            server.shutdown()


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""OpenCode 2 provider for the local Metal LFM3 worker."""
import argparse
import contextlib
import hmac
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import secrets
import select
import signal
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import generate
import native
import responses
from batching import BatchWorker, Busy
from protocol import Decoder, compact, render, require

MODEL = "lfm3-omni:latest"
WORKER = Path(__file__).resolve().parents[1] / ".build/release/lfm3-check"


def provider(url, *, images=False, generate_content=False):
    inputs = ["text", "image"] if images else ["text"]
    if generate_content:
        inputs = ["text", "image", "audio", "video"]
    return dict(name="MetalEngine", env=["METALENGINE_KEY"],
                package="@opencode/ai/providers/google" if generate_content else "@opencode/ai/providers/openai-compatible",
                settings=dict(baseURL=url + ("/v1beta" if generate_content else "/v1")),
                models={"omni": dict(modelID=MODEL, name="LFM3 Omni · Metal",
                                     limit=dict(context=32768, output=2048),
                                     capabilities=dict(tools=True, output=["text"],
                                                       input=inputs,
                                                       temperature=False,
                                                       reasoning=dict(supported=False)))})


class Worker:
    entrypoint = "--agent-worker"
    buffer_size = 0
    cancellable = True

    def __init__(self, *flags):
        self.flags = flags
        self.lock = threading.Lock()
        self.last_finished = time.monotonic()
        self.proc = None

    def start(self):
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            self.proc = subprocess.Popen([WORKER, self.entrypoint, *self.flags], bufsize=self.buffer_size,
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
            p.stdin.flush()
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
                if not finished and not self.cancellable:
                    self.close()
                elif not finished and p.poll() is None:
                    p.stdin.write(b"\n")
                    while select.select([p.stdout], [], [], 5)[0]:
                        data = p.stdout.readline()
                        if not data or data.startswith((b"done ", b"error ")):
                            break
                    else:
                        self.close()
        finally:
            self.last_finished = time.monotonic()
            self.lock.release()


class EmbeddingWorker(Worker):
    """One encoder, with a separate bounded pipe for interactive text."""
    def __init__(self):
        super().__init__()
        self.index_lock = threading.Lock()
        self.lifecycle = threading.Lock()
        self.closed = False
        self.queries = None

    def start(self):
        # Called under lifecycle. Each lane has at most one outstanding reply.
        if self.closed:
            raise RuntimeError("Embedding worker stopped")
        if self.proc is not None and self.proc.poll() is None:
            return
        self.close()
        parent, child = socket.socketpair()
        with parent, child:
            fd = child.fileno()
            self.proc = subprocess.Popen(
                [WORKER, "--embed-worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                pass_fds=(fd,), env=dict(os.environ, METALENGINE_QUERY_FD=str(fd)))
            self.queries = (parent.makefile("wb"), parent.makefile("rb"))
        if self.proc.stdout.readline() != b"ready\n":
            self.close()
            raise RuntimeError("Embedding worker failed to start")

    def close(self):
        super().close()
        if self.queries is not None:
            for stream in self.queries:
                stream.close()
            self.queries = None

    @contextlib.contextmanager
    def turn(self, request):
        texts = request.get("texts", [request.get("text", "")])
        quick = "image" not in request and len(texts) <= 4 and all(len(s.encode()) <= 512 for s in texts)
        lane = self.lock if quick else self.index_lock
        if not lane.acquire(timeout=90):
            raise TimeoutError("Embedding worker busy")
        try:
            with self.lifecycle:
                self.start()
                proc = self.proc
                writer, reader = self.queries if quick else (proc.stdin, proc.stdout)
            try:
                writer.write((compact(request) + "\n").encode())
                writer.flush()
                if not select.select([reader], [], [], 120)[0]:
                    raise TimeoutError("Embedding worker stalled")
                line = reader.readline()
                if not line.startswith((b"done ", b"error ")):
                    raise RuntimeError("Embedding worker stopped")
            except BaseException:
                with self.lifecycle:
                    if proc is self.proc:
                        proc.kill()
                        self.close()
                raise
            yield iter([line.decode().rstrip("\n")])
        finally:
            self.last_finished = time.monotonic()
            lane.release()

    def shutdown(self):
        with self.lock, self.index_lock:
            self.closed = True
            self.close()

    def reclaim(self):
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self.index_lock.acquire(blocking=False):
                try:
                    if self.proc and time.monotonic() - self.last_finished >= 600:
                        self.close()
                finally:
                    self.index_lock.release()
        finally:
            self.lock.release()


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, port=0, worker=None, *, idle_seconds=None, embeddings=None, embeddings_only=False):
        self.idle_seconds = idle_seconds
        super().__init__(("127.0.0.1", port), Chat)
        self.url = "http://127.0.0.1:" + str(self.server_address[1])
        self.key = secrets.token_hex(32)
        self.embeddings = embeddings
        if embeddings:
            from embeddings import TextQueue
            self.embedding_queue = TextQueue(embeddings, self.socket)
        self.embeddings_only = embeddings_only
        self.worker = worker or Worker()
        self.chat_images = isinstance(self.worker, Worker) and "--chat-images" in self.worker.flags
        self.generate_content = isinstance(self.worker, Worker) and "--chat-media" in self.worker.flags
        self.closing = threading.Event()
        self.auxiliary = threading.BoundedSemaphore(1)
        self.uploads = threading.BoundedSemaphore(4)
        movies = self.generate_content or isinstance(self.worker, BatchWorker)
        self.scratch = tempfile.TemporaryDirectory(prefix="metale-http-") if movies else None

    def service_actions(self):
        # Called by serve_forever, including during periods with no connections.
        if self.embeddings:
            self.embeddings.reclaim()
        worker = self.worker
        if self.idle_seconds is None or not worker.lock.acquire(blocking=False):
            return
        try:
            if worker.proc is not None and time.monotonic() - worker.last_finished >= self.idle_seconds:
                worker.close()
        finally:
            worker.lock.release()

    def server_close(self):
        self.closing.set()
        super().server_close()
        self.worker.close()
        if self.embeddings:
            self.embeddings.shutdown()
        if self.scratch:
            self.scratch.cleanup()


class Chat(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass  # No prompts, headers or client paths in logs.

    def authorized(self):
        if self.path == responses.ROUTE and self.server.generate_content:
            keys = self.headers.get_all("Authorization", [])
            return (self.headers.get("Origin") is None and len(keys) == 1 and keys[0].isascii()
                    and hmac.compare_digest(keys[0], "Bearer " + self.server.key))
        if self.server.generate_content:
            keys = self.headers.get_all("x-goog-api-key", [])
            return (self.headers.get("Origin") is None and len(keys) == 1 and keys[0].isascii()
                    and hmac.compare_digest(keys[0], self.server.key))
        value = self.headers.get("Authorization", "")
        return not self.headers.get("Origin") and value.isascii() and hmac.compare_digest(
            value, "Bearer " + self.server.key)

    def reply(self, code, data):
        self.reply_json(code, compact(data).encode())

    def reply_json(self, code, raw, *, reuse=False):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if reuse:
            self.send_header("Connection", "keep-alive")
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
        ids = [] if self.server.embeddings_only else [MODEL]
        if self.server.embeddings:
            import embeddings
            ids.append(embeddings.MODEL)
        self.reply(200, dict(object="list", data=[dict(id=m, object="model", owned_by="local", created=0) for m in ids]))

    def sse(self, data):
        self.wfile.write(("data: " + compact(data) + "\n\n").encode())

    def reuse_embedding_connection(self, length):
        # HTTP/1.0 defaults to close on every request. Only opt in after a
        # successful, fully consumed HTTP/1.1 embedding POST. The next
        # request goes through the normal authentication and upload limits.
        connections = self.headers.get_all("Connection", [])
        if (self.request_version != "HTTP/1.1" or self.server.closing.is_set()
                or self.headers["Content-Length"] != str(length)
                or (connections and [v.lower() for v in connections] != ["keep-alive"])):
            return False
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return True

    def do_POST(self):
        if self.server.closing.is_set():
            return self.fail(503, "Server closing")
        self.streaming = False
        if not self.authorized():
            return self.fail(401, "Session key required")
        extension = self.path in native.LIMITS and isinstance(self.server.worker, BatchWorker)
        gemini = self.server.generate_content
        route = f"/v1beta/models/{MODEL}:streamGenerateContent?alt=sse" if gemini else "/v1/chat/completions"
        codex = gemini and self.path == responses.ROUTE
        self.response_stream = None
        embedding = False
        if self.server.embeddings:
            import embeddings
            embedding = self.path == embeddings.ROUTE
        if not embedding and (self.server.embeddings_only or (not extension and not codex and self.path != route)):
            return self.fail(404, "Unknown endpoint")
        batch = isinstance(self.server.worker, BatchWorker)
        attachments = batch or self.server.chat_images or gemini
        upload_slot = False
        try:
            length = int(self.headers.get("Content-Length", "0"))
            maximum = native.LIMITS.get(self.path, native.LIMITS[native.MEDIA] if attachments else 2**20)
            if embedding:
                maximum = embeddings.MAX_BODY
            require(0 < length <= maximum
                    and len(self.headers.get_all("Content-Length", [])) == 1
                    and not self.headers.get_all("Transfer-Encoding"), "Expected bounded JSON body")
            if embedding or extension or length > 2**20:
                upload_slot = self.server.uploads.acquire(blocking=False)
                if not upload_slot:
                    return self.fail(429, "Media slots busy")
            payload = self.rfile.read(length)
            require(len(payload) == length, "Incomplete JSON body")
            body = json.loads(payload)
            del payload
            if embedding:
                raw = embeddings.embed(self.server.embeddings, body, self.server.embedding_queue, as_json=True)
                return self.reply_json(200, raw, reuse=self.reuse_embedding_connection(length))
            if codex:
                body, mapping = responses.translate(body, MODEL)
                self.response_stream = responses.Stream(self.sse, mapping)
            elif gemini:
                body = generate.translate(body, MODEL)
            require(isinstance(body, dict) and body["model"] == MODEL, "Unknown model")
            require(type(body.get("stream", False)) is bool and isinstance(body.get("stream_options", {}), dict),
                    "Invalid stream options")
            if extension:
                return native.handle(self, body, WORKER)
            parts = []
            request, tools = render(body, attachments=parts if attachments else None, responses=codex)
            session = native.cache_session(body)
            require(all(isinstance(s, str) or type(s) is int for s in request["pieces"]), "Invalid text")
            text_size = len(compact(request).encode())
            require(length <= 2**20 or (parts and text_size <= 2**20),
                    "Chat text exceeds 1 MiB")
            with contextlib.ExitStack() as stack:
                if parts:
                    if not upload_slot:
                        upload_slot = self.server.uploads.acquire(blocking=False)
                        if not upload_slot:
                            return self.fail(429, "Media slots busy")
                    directory = None
                    if batch or gemini:
                        directory = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=self.server.scratch.name)))
                    else:
                        require(all(part["type"] == "image_url" for _, part in parts),
                                "OpenCode accepts inline images only")
                    request["attachments"] = native.chat_attachments(parts, directory)
                    request["cacheSession"] = session
                    if gemini:
                        # Conversation IDs are cache namespaces, never credentials.
                        # Missing or ambiguous IDs keep the private session path.
                        name = "thread-id" if codex else "x-opencode-session-id"
                        values = self.headers.get_all(name, [])
                        if (len(values) == 1 and 1 <= len(values[0]) <= 128
                                and values[0].isascii() and values[0].isprintable() and not values[0].isspace()):
                            request["prefixScope"] = name + ":" + values[0]
                with self.server.worker.turn(request, self.connection) as lines:
                    self.complete(body, tools, lines)
        except Busy:
            self.fail(429, "Worker queue full")
        except ConnectionError:
            return
        except (ValueError, AttributeError, KeyError, TypeError, RecursionError) as error:
            reason = str(error) if type(error) is ValueError else "Invalid completion request or tool arguments"
            if self.streaming and self.response_stream:
                self.response_stream.failed(reason)
            elif self.streaming:
                self.sse({"error": {"message": reason, "type": "invalid_response_error"}})
            else:
                self.fail(400, reason)
        except (OSError, RuntimeError) as error:
            print("Worker error:", type(error).__name__, file=sys.stderr, flush=True)
            if self.streaming and self.response_stream:
                self.response_stream.failed("Worker error")
            elif self.streaming:
                self.sse({"error": {"message": "Worker error", "type": "server_error"}})
            else:
                self.fail(503, "Worker unavailable")

        finally:
            if upload_slot:
                self.server.uploads.release()

    def complete(self, body, tools, lines, transcription=False):
        start = next(lines)
        if start == "error media":
            return self.fail(400, "Invalid or unsupported media")
        if start == "error context":
            return self.fail(400, "Prompt exceeds the 32768-token context")
        _, count, cached, *visual = start.split()
        details = {"cached_tokens": int(cached)}
        if visual:
            hits, misses = map(int, visual)
            details.update(visual_cache_hits=hits, visual_cache_misses=misses)
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, model=MODEL, created=int(time.time()))
        decoder = Decoder(tools)
        parts = []

        def chunk(delta, finish=None):
            self.sse(dict(meta, object="chat.completion.chunk",
                          choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        gemini = self.server.generate_content
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.streaming = True
            if self.response_stream:
                self.response_stream.start()
            elif not gemini:
                chunk(dict(role="assistant"))
        for line in lines:
            if line.startswith("done "):
                _, reason, generated = line.split()
                break
            text = decoder.push(line)
            if text:
                if self.response_stream:
                    self.response_stream.delta(text)
                elif gemini:
                    self.sse(generate.event([dict(text=text)]))
                elif self.streaming:
                    chunk(dict(content=text))
                else:
                    parts.append(text)
        if transcription:
            return self.reply(200, dict(text="".join(parts)))
        require(decoder.state == "text" or reason == "length", "Incomplete tool call")
        # Never hand partial arguments to a client, even at the generation cap.
        calls = decoder.calls if reason == "stop" else []
        if calls:
            reason = "tool_calls"
        usage = dict(prompt_tokens=int(count), completion_tokens=int(generated),
                     total_tokens=int(count) + int(generated),
                     prompt_tokens_details=details)
        if self.response_stream:
            self.response_stream.finish(calls, reason, usage)
        elif gemini:
            self.sse(generate.final(calls, reason, usage))
        elif self.streaming:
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


def service_key(path):
    with path.open("rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("The service key must be a private file owned by this user")
        key = file.read(66).removesuffix(b"\n")
    if len(key) != 64 or any(c not in b"0123456789abcdef" for c in key):
        raise ValueError("Expected a 32-byte lowercase hexadecimal service key")
    return key.decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-content", action="store_true",
                      help="Use the local OpenCode GenerateContent adapter for images, WAV and MP4/MOV")
    mode.add_argument("--text-only", action="store_true", help="Disable image input for this session")
    parser.add_argument("--no-media-prefix", action="store_true",
                        help="Use fresh KV for every multimodal request")
    parser.add_argument("--no-tail-checkpoint", action="store_true",
                        help="Disable additional checkpoints for long text prompts")
    parser.add_argument("--service-port", type=int, help="Serve GenerateContent on loopback without launching OpenCode")
    parser.add_argument("--key-file", type=Path, help="Owner-only key for the persistent service")
    parser.add_argument("--idle-seconds", type=int, help="Unload an idle service worker after this interval (default 600)")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="OpenCode arguments after --")
    options = parser.parse_args()
    args = options.args
    if args[:1] == ["--"]:
        args = args[1:]
    flags = [] if options.text_only else ["--chat-images"]
    if options.generate_content:
        flags = ["--chat-media"]
    if options.no_media_prefix:
        flags.append("--no-media-prefix")
    if options.no_tail_checkpoint:
        flags.append("--no-tail-checkpoint")
    if options.service_port is not None:
        if not 1024 <= options.service_port <= 65535 or not options.key_file or not options.generate_content or args:
            parser.error("Service mode requires --generate-content, --service-port 1024–65535 and --key-file only")
        idle = 600 if options.idle_seconds is None else options.idle_seconds
        if idle < 1:
            parser.error("--idle-seconds must be positive")
        try:
            key = service_key(options.key_file)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        with Server(options.service_port, Worker(*flags), idle_seconds=idle) as server:
            server.key = key
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            with contextlib.suppress(KeyboardInterrupt):
                server.serve_forever(poll_interval=1)
        return 0
    if options.key_file is not None or options.idle_seconds is not None:
        parser.error("--key-file and --idle-seconds require --service-port")
    config = json.loads(os.environ.get("OPENCODE_CONFIG_CONTENT") or "{}")
    with Server(worker=Worker(*flags)) as server:
        config.setdefault("providers", {})["local-metal"] = provider(
            server.url, images=server.chat_images, generate_content=server.generate_content)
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

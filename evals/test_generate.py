"""OpenCode GenerateContent wire format, without a model or a Google account."""
import base64
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import generate
import serve
from protocol import render

ROUTE = f"/v1beta/models/{serve.MODEL}:streamGenerateContent?alt=sse"


def upload(mime, value):
    return dict(inlineData=dict(mimeType=mime, data=base64.b64encode(value).decode()))


def body(*parts):
    return dict(contents=[dict(role="user", parts=list(parts) or [dict(text="Hello")])])


class Recorder(serve.Worker):
    def __init__(self):
        super().__init__("--chat-media")
        self.rows = []

    @contextmanager
    def turn(self, request, client):
        self.rows.append(request)
        for part in request.get("attachments", []):
            if "video" in part:
                self.movie = Path(part["video"]).read_bytes()
        yield iter(["start 8 3", "bytes T0s=", "done stop 1"])


class GenerateContent(unittest.TestCase):
    def test_no_effort_variants(self):
        for options in [{}, {"images": True}, {"generate_content": True}]:
            model = serve.provider("http://127.0.0.1", **options)["models"]["omni"]
            self.assertEqual(model["capabilities"]["reasoning"], {"supported": False})

    def test_private_key(self):
        with tempfile.TemporaryDirectory() as folder:
            key = Path(folder) / "key"
            key.write_text("a" * 64 + "\n")
            key.chmod(0o600)
            self.assertEqual(serve.service_key(key), "a" * 64)
            key.chmod(0o644)
            with self.assertRaises(ValueError):
                serve.service_key(key)
            key.chmod(0o600)
            key.write_text("bad")
            with self.assertRaises(ValueError):
                serve.service_key(key)

    def test_idle_service(self):
        worker = serve.Worker("--chat-media")
        with serve.Server(worker=worker, idle_seconds=600) as server, patch.object(worker, "close") as close:
            server.service_actions()
            self.assertIsNone(worker.proc)
            worker.proc = object()
            try:
                with patch("serve.time.monotonic", return_value=worker.last_finished + 599):
                    server.service_actions()
                with patch("serve.time.monotonic", return_value=worker.last_finished + 600):
                    with worker.lock:
                        server.service_actions()
                    close.assert_not_called()
                    server.service_actions()
                    close.assert_called_once()
            finally:
                worker.proc = None

    def test_route(self):
        worker = Recorder()
        with serve.Server(worker=worker) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                def send(data, code, headers=None, path=ROUTE):
                    conn = http.client.HTTPConnection(*server.server_address, timeout=5)
                    try:
                        conn.request("POST", path, body=json.dumps(data),
                                     headers=headers or {"x-goog-api-key": server.key})
                        reply = conn.getresponse()
                        raw = reply.read()
                        self.assertEqual(reply.status, code, raw)
                        return raw
                    finally:
                        conn.close()

                send(body(), 401, {"Authorization": "Bearer " + server.key})
                send(body(), 401, {"x-goog-api-key": server.key, "Origin": "https://example.org"})
                send(body(), 404, path="/v1/chat/completions")
                send(body(dict(fileData=dict(fileUri="file:///tmp/example"))), 400)
                send(body(upload("audio/wav", b"invalid")), 400)
                send(body(upload("video/mp4", b"0000ftyp"), upload("audio/wav", b"invalid")), 400)
                self.assertEqual(worker.rows, [])
                wav, movie = b"RIFF0000WAVE", b"0000ftypmovie"
                req = body(dict(text="Describe"), upload("audio/wav", wav), upload("video/mp4", movie))
                chunks = [json.loads(line[6:]) for line in send(req, 200).splitlines() if line]
                self.assertEqual(chunks[0]["candidates"][0]["content"]["parts"], [{"text": "OK"}])
                self.assertEqual(chunks[-1]["candidates"][0]["finishReason"], "STOP")
                self.assertEqual(chunks[-1]["usageMetadata"]["cachedContentTokenCount"], 3)
                self.assertNotIn("prefixScope", worker.rows[0])
                send(req, 200, {"x-goog-api-key": server.key, "x-opencode-session-id": "abc"})
                self.assertEqual(worker.rows[-1]["prefixScope"], "x-opencode-session-id:abc")
                wave, video = worker.rows[0]["attachments"]
                self.assertEqual(base64.b64decode(wave["wave"]), wav)
                self.assertEqual(worker.movie, movie)
                self.assertEqual(wave["at"], video["at"])
                self.assertEqual(list(Path(server.scratch.name).iterdir()), [])
            finally:
                server.shutdown()

    def test_tools(self):
        args = {"path": "test.txt"}
        fn = dict(name="read", arguments=json.dumps(args))
        call = dict(id="call_1", function=fn)
        part = generate.final([call], "stop", dict(prompt_tokens=9, completion_tokens=5, total_tokens=14,
                                                   prompt_tokens_details={"cached_tokens": 0}))
        message = part["candidates"][0]["content"]
        self.assertEqual(message["parts"][0]["functionCall"], dict(id="call_1", name="read", args=args))
        message["parts"][0]["thoughtSignature"] = "skip_thought_signature_validator"
        result = dict(id="call_1", name="read", response=dict(name="read", content="value"))
        req = body(dict(text="read it"))
        req.update(systemInstruction=dict(parts=[dict(text="Help")]),
                   tools=[dict(functionDeclarations=[dict(name="read", parametersJsonSchema={"type": "object"})])],
                   generationConfig=dict(maxOutputTokens=17))
        req["contents"].extend([message, dict(role="user", parts=[dict(functionResponse=result)])])
        request, tools = render(generate.translate(req, serve.MODEL), attachments=[])
        self.assertEqual(request["limit"], 17)
        self.assertIn("read", tools)
        self.assertIn("\nvalue\n", request["pieces"])
        result["name"] = "write"
        with self.assertRaises(ValueError):
            generate.translate(req, serve.MODEL)

    def test_no_silent_degradation(self):
        for request in [body(upload("audio/mp3", b"x")), body(dict(text="x", fileData={})),
                        dict(body(), generationConfig={"temperature": 0.5}),
                        dict(body(), toolConfig={"functionCallingConfig": {"mode": "ANY"}})]:
            with self.assertRaises(ValueError):
                render(generate.translate(request, serve.MODEL), attachments=[])

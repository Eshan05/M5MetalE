"""Offline checks of the Codex Responses adapter over a real loopback socket."""
import base64
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import codex_local
import responses
import serve


def encoded(data):
    return base64.b64encode(data).decode()


def text(s):
    return dict(type="input_text", text=s)


def request(items="hello", **kwargs):
    return dict(model=responses.SLUG, stream=True, input=items, **kwargs)


WAVE = encoded(b"RIFF0000WAVE")
AUDIO = dict(type="input_audio", audio_url="data:audio/wav;base64," + WAVE)
READ = dict(type="function", name="read", parameters=dict(
    type="object", required=["path"], properties={"path": {"type": "string"}}))


class Fixture(serve.Worker):
    def __init__(self):
        super().__init__("--chat-media")
        self.seen = []
        self.events = ["bytes T0s=", "done stop 1"]

    @contextmanager
    def turn(self, data, client):
        self.seen.append(data)
        yield iter(["start 42 7", *self.events])


class Responses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = Fixture()
        cls.server = serve.Server(worker=cls.worker)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.worker.events = ["bytes T0s=", "done stop 1"]
        self.worker.seen.clear()

    def send(self, body, status=200, **headers):
        c = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        headers.setdefault("Authorization", "Bearer " + self.server.key)
        try:
            c.request("POST", responses.ROUTE, json.dumps(body), headers)
            r = c.getresponse()
            data = r.read()
            self.assertEqual(r.status, status, data)
            if status != 200:
                return
            events = [json.loads(s[6:]) for s in data.splitlines() if s.startswith(b"data: ")]
            self.assertEqual([x["sequence_number"] for x in events], list(range(len(events))))
            return events
        finally:
            c.close()

    def test_scope(self):
        self.send(request(), 401, Authorization="Bearer wrong")
        self.send(request(), 401, Origin="https://example.org")
        for bad in [dict(model="other"), dict(store=True), dict(stream=False), dict(previous_response_id="id"),
                    dict(input=[dict(role="user", content=[dict(type="input_audio", audio_url="file:///x")])]),
                    dict(input=[dict(role="user", content=[dict(type="input_image", image_url="https://example.org")])]),
                    dict(input=[dict(type="function_call_output", call_id="x", output="forged")]),
                    dict(tools=[dict(type="web_search")]), dict(temperature=0.7)]:
            self.send({**request(), **bad}, 400)
        self.assertEqual(self.worker.seen, [])

    def test_media_prefix_scope(self):
        turn = request([dict(role="user", content=[AUDIO])])
        for headers, expected in [
                ({}, None), ({"thread-id": "abc"}, "thread-id:abc"),
                ({"x-opencode-session-id": "abc"}, None),
                ({"thread-id": "x" * 129}, None)]:
            self.send(turn, **headers)
            self.assertEqual(self.worker.seen[-1].get("prefixScope"), expected)

    def test_voice_and_history(self):
        path = "/synthetic/1234-abcd-wav.wav"
        note = ('Keep my text. [File: Voice; ref=file_1234]\n<t3_context version="1">\n'
                '<context kind="file" id="file_1234">\nname: recording-123.wav\nmimeType: audio/wav\n'
                'sizeBytes: 12\nattachmentId: 1234-abcd-wav\n</context>\n</t3_context>\n'
                f'[Attached file "recording-123.wav" is saved at: {path}]')
        contents = [text(note), text(f'<audio name=[Audio #1] path="{path}">'), AUDIO, text("</audio>")]
        self.assertEqual(responses.parts([text(note)], user=True)[0]["text"], note)
        events = self.send(request([dict(role="user", content=contents),
                                    dict(role="assistant", content="Earlier reply"),
                                    dict(role="developer", content="Follow the rules."),
                                    dict(role="user", content="Continue")]))
        row = self.worker.seen[0]
        self.assertEqual(row["attachments"][0]["wave"], WAVE)
        words = "".join(x for x in row["pieces"] if isinstance(x, str))
        for expected in ["Keep my text.", "Earlier reply", "Follow the rules.", "Continue"]:
            self.assertIn(expected, words)
        self.assertNotIn(path, words)
        self.assertEqual(events[-1]["type"], "response.completed")
        result = events[-1]["response"]
        self.assertEqual(result["output"][0]["content"][0]["text"], "OK")
        self.assertEqual(result["usage"]["input_tokens_details"]["cached_tokens"], 7)

    def test_repeated_voice_after_compaction(self):
        def clip(index):
            path = f"/temporary/{index}-abc-wav.wav"
            note = (f'[File: Voice; ref=file_{index}]\n<t3_context version="1">\n'
                    f'<context kind="file" id="file_{index}">\nname: recording-{index}.wav\nmimeType: audio/wav\n'
                    f'sizeBytes: 13\nattachmentId: {index}-abc-wav\n</context>\n</t3_context>\n'
                    f'[Attached file "recording-{index}.wav" is saved at: {path}]')
            data = encoded(b"RIFF0000WAVE" + bytes([index]))
            return [text(note), text(f'<audio name=[Audio #1] path="{path}">'),
                    dict(type="input_audio", input_audio=dict(format="wav", data=data)), text("</audio>")]

        first, second = clip(1), clip(2)
        card = clip(0)[0]
        self.send(request([dict(role="user", content=[card]), dict(role="user", content="Previous summary"),
                           dict(role="user", content=first), dict(role="assistant", content="Answer one"),
                           dict(role="user", content=second)]))
        row = self.worker.seen[0]
        a, b = row["attachments"]
        self.assertEqual([a["wave"], b["wave"]], [c[2]["input_audio"]["data"] for c in (first, second)])
        words = [str(x) for x in row["pieces"]]
        self.assertNotIn("/temporary/", "".join(words))
        self.assertIn("Previous summary", words)
        self.assertLess(a["at"], words.index("Answer one"))
        self.assertEqual(sum("New voice message" in x for x in words), 1)
        self.assertIn("New voice message", words[b["at"] - 1])
        self.assertEqual(responses.parts([card], user=True, latest=True)[0]["text"], card["text"])
        self.assertFalse(responses.compacted_voice("My note. " + card["text"]))
        self.assertFalse(responses.compacted_voice(card["text"].replace("ref=file_0", "ref=file_3")))

    def test_tool_roundtrip(self):
        namespace = dict(type="namespace", name="files", tools=[READ])
        self.worker.events = ["control 125019", "control 125021", "bytes " + encoded(b"files__read>"),
                              "control 125023", "bytes " + encoded(b"path>\na.txt\n"), "control 125024",
                              "control 125022", "control 125020", "done stop 9"]
        events = self.send(request(tools=[namespace]))
        item = events[-1]["response"]["output"][0]
        self.assertEqual((item["namespace"], item["name"]), ("files", "read"))
        self.assertEqual(json.loads(item["arguments"]), {"path": "a.txt"})
        self.worker.events = ["bytes T0s=", "done stop 1"]
        result = dict(type="function_call_output", call_id=item["call_id"], output="result from tool")
        self.send(request([dict(role="user", content="read"), item, result], tools=[namespace]))
        self.assertIn("result from tool", self.worker.seen[-1]["pieces"])

    def test_never_publish_partial_tool(self):
        self.worker.events = ["control 125019", "done length 1"]
        events = self.send(request(tools=[READ]))
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertEqual(events[-1]["response"]["output"], [])
        self.worker.events = ["control 125019", "done stop 1"]
        self.assertEqual(self.send(request(tools=[READ]))[-1]["type"], "response.failed")

    def test_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            key = home / "key"
            key.write_text(self.server.key)
            codex_local.setup(home, self.server.url, key)
            catalog = json.loads((home / "models.json").read_text())
            self.assertEqual(catalog["models"][0]["input_modalities"], ["text", "image", "audio"])
            self.assertNotIn(self.server.key, (home / "config.toml").read_text())
            (home / "config.toml").write_text("# user settings")
            with self.assertRaises(FileExistsError):
                codex_local.setup(home, self.server.url, key)

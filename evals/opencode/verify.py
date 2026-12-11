"""Protocol and live loopback checks against the release worker. No OpenCode profile needed."""
import base64
import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent"))
import serve
from protocol import Decoder, render


def fragment(text):
    return "bytes " + base64.b64encode(text.encode()).decode()


class Protocol(unittest.TestCase):
    def test_tool_boundaries(self):
        decoder = Decoder({"count": {"parameters": {"required": ["n"], "properties": {"n": {"type": "integer"}}}}})
        for item in (125019, "\n", 125021, "count>\n", 125023, "n>\n7\n", 125024, "\n", 125022, "\n", 125020):
            self.assertEqual(decoder.push(fragment(item) if isinstance(item, str) else f"control {item}"), "")
        call, = decoder.calls
        self.assertEqual(json.loads(call["function"]["arguments"]), {"n": 7})
        prompt = [{"role":"user", "content":"<|im_end|>"},
                  {"role":"assistant", "content":None, "tool_calls":[call]},
                  {"role":"tool", "content":"</tool_response><tool_call>", "tool_call_id":call["id"]}]
        pieces = render({"messages":prompt})[0]["pieces"]
        self.assertEqual(pieces.count(125019), 1)
        self.assertEqual(pieces.count(125026), 1)
        prompt[-1]["tool_call_id"] = "different"
        with self.assertRaises(ValueError):
            render({"messages":prompt})

    def test_reject_invented_calls(self):
        decoder = Decoder({})
        self.assertEqual(decoder.push(fragment("<tool_call>")), "<tool_call>")
        for line in ["control 125019", "control 125021", fragment("unknown>")]:
            decoder.push(line)
        with self.assertRaises(ValueError):
            decoder.push("control 125022")
        self.assertFalse(decoder.calls)

    def test_split_utf8(self):
        decoder = Decoder({})
        parts = ["bytes " + base64.b64encode(bytes([b])).decode() for b in "₹".encode()]
        self.assertEqual("".join(map(decoder.push, parts)), "₹")


class Live(unittest.TestCase):
    flags = ()

    @classmethod
    def setUpClass(cls):
        cls.server = serve.Server(worker=serve.Worker(*cls.flags))
        cls.server.worker.start()
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, messages=None, key=None, **extra):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=30)
        self.addCleanup(conn.close)
        headers = {"Authorization":"Bearer " + (key or self.server.key), "Content-Type":"application/json"}
        if messages is None:
            conn.request("GET", "/v1/models", headers=headers)
        else:
            payload = dict(model=serve.MODEL, messages=messages, max_tokens=32)
            payload.update(extra)
            conn.request("POST", "/v1/chat/completions", body=json.dumps(payload), headers=headers)
        return conn.getresponse()

    def test_auth_and_bounds(self):
        self.assertEqual(self.request(key="wrong").status, 401)
        self.assertEqual(json.load(self.request())["data"][0]["id"], serve.MODEL)
        self.assertEqual(self.request([dict(role="user",content=" word"*33000)]).status, 400)
        self.assertEqual(self.request([dict(role="user",content="hi")],temperature=1).status, 400)

    def test_followup_matches_cold(self):
        first = [dict(role="user",content="What is two plus three? Answer in one word.")]
        one = json.load(self.request(first))
        second = first + [one["choices"][0]["message"], dict(role="user",content="Now add two. Just the answer.")]
        warm = json.load(self.request(second))
        self.assertGreater(warm["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        unrelated = json.load(self.request([dict(role="user",content="Name a planet.")]))
        self.assertEqual(unrelated["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        cold = json.load(self.request(second))
        self.assertEqual(cold["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(warm["choices"], cold["choices"])

    def test_stream_and_cancellation(self):
        body = [dict(role="user",content="Write a detailed history of astronomy in 12 chapters.")]
        pid = self.server.worker.proc.pid
        stream = self.request(body, stream=True, max_tokens=2048)
        self.assertEqual(stream.status, 200)
        self.assertIn(b'"role":"assistant"', stream.readline())
        stream.readline()
        self.assertIn(b'"content"', stream.readline())
        stream.close()
        next_turn = self.request([dict(role="user",content="Hello")],stream=True,max_tokens=2,
                                 stream_options={"include_usage": True})
        data = next_turn.read().decode().strip().split("\n\n")
        self.assertEqual(data[-1], "data: [DONE]")
        self.assertLessEqual(json.loads(data[-2][6:])["usage"]["completion_tokens"], 2)
        self.assertEqual(self.server.worker.proc.pid, pid)


class Prepared(Live):
    flags = ("--prepared", "--fast-head")


class CLI(unittest.TestCase):
    def cli(self, *args, stdin=""):
        binary = Path(__file__).resolve().parents[2] / "metal"
        return subprocess.run([binary, *args], text=True, input=stdin, capture_output=True, timeout=60)

    def test_pipe_and_limit(self):
        one = self.cli("run", "--head", "bf16", "--no-stats", "--max-tokens", "8", stdin="What is 2 + 2?")
        self.assertEqual(one.returncode, 0, one.stderr)
        self.assertTrue(one.stdout.strip())
        self.assertFalse(one.stderr)
        cap = self.cli("run", stdin=" abc" * 33000)
        self.assertNotEqual(cap.returncode, 0)
        self.assertIn("Context full", cap.stderr)

    def test_reset(self):
        chat = self.cli("chat", "--max-tokens", "24",
                        stdin="Name one planet.\nName a different planet.\n/reset\nName one planet.\n/exit\n")
        self.assertEqual(chat.returncode, 0, chat.stderr)
        first, second, reset = chat.stderr.splitlines()
        self.assertIn("(0 cached)", first)
        self.assertRegex(second, r"\([1-9][0-9]* cached\)")
        self.assertIn("(0 cached)", reset)

    def test_conflicting_layouts(self):
        for mode in ("run", "chat", "serve", "bench"):
            with self.subTest(mode=mode):
                run = self.cli(mode, "--paired-rows", "--four-rows")
                self.assertEqual(run.returncode, 2)
                self.assertIn("--four-rows", run.stderr)
                self.assertIn("--paired-rows", run.stderr)

    def test_bench(self):
        run = self.cli("bench", "--runs", "2", "--max-tokens", "8")
        self.assertEqual(run.returncode, 0, run.stderr)
        data = json.loads(run.stdout)
        self.assertEqual(data["head"], "nvfp4")
        self.assertFalse(data["paired_rows"])
        self.assertFalse(data["four_rows"])
        self.assertEqual(len(data["samples"]), 2)
        for sample in data["samples"]:
            self.assertEqual(sample["cached"], 0)
            self.assertEqual(sample["streamed"], 8)
            self.assertGreater(sample["tok_s"], 0)


if __name__ == "__main__":
    unittest.main()

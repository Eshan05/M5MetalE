"""Protocol and live loopback checks against the release worker. No OpenCode profile needed."""
import base64
import http.client
import json
from pathlib import Path
import struct
import subprocess
import zlib
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent"))
import serve
from protocol import Decoder, render


def fragment(text):
    return "bytes " + base64.b64encode(text.encode()).decode()


class Protocol(unittest.TestCase):
    def test_provider_inputs(self):
        for images, expected in [(False, ["text"]), (True, ["text", "image"])]:
            model = serve.provider("http://127.0.0.1", images=images)["models"]["omni"]
            self.assertEqual(model["capabilities"]["input"], expected)
            self.assertTrue(model["capabilities"]["tools"])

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


class Loopback(unittest.TestCase):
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


class Live(Loopback):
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

    def test_interleaved_chats_and_edits(self):
        def ask(messages, hit):
            result = json.load(self.request(messages, max_tokens=12))
            self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, hit)
            return result["choices"][0]["message"]

        histories = []
        for value in ("indigo", "orange"):
            first = [dict(role="user", content=f"Our color is {value}. Just say OK.")]
            histories.append(first + [ask(first, False), dict(role="user", content="Repeat our color only.")])
        resumed = [ask(history, True) for history in histories]
        for history, answer in zip(histories, resumed):
            # A changed first turn cannot borrow either saved continuation.
            edited = [dict(role="user", content="Only say OK. Color changed to teal.")] + history[1:]
            ask(edited, False)
            self.assertEqual(ask(history, False), answer)

    def test_shared_template_branches(self):
        def ask(question, system, expected):
            messages = [dict(role="system", content=system), dict(role="user", content=question)]
            result = json.load(self.request(messages, max_tokens=12))
            self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], expected)
            return result["choices"]

        prompt = "Answer briefly." + " record" * 600
        first = ask("Reply with the letter A.", prompt, 0)
        ask("Reply with the letter B.", prompt, 512)
        self.assertEqual(first, ask("Reply with the letter A.", prompt, 512))
        ask("Reply with the letter A.", "Modified " + prompt, 0)
        ask("Reply with the letter A.", "Short instructions.", 0)
        ask("Reply with the letter B.", "Short instructions.", 0)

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


class OpenCodeImages(Loopback):
    flags = ("--chat-images",)

    @staticmethod
    def image(rgb):
        def chunk(key, data):
            return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))
        header = struct.pack(">IIBBBBB", 512, 512, 8, 2, 0, 0, 0)
        pixels = zlib.compress((bytes([0]) + bytes(rgb) * 512) * 512)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        return dict(type="image_url", image_url=dict(url=url))

    def test_media_isolated_from_text_and_other_images(self):
        seed = [dict(role="user", content="Remember ALPHA. Only reply OK.")]
        first = json.load(self.request(seed))
        total = None
        for color, rgb in [("blue", (0,0,255)), ("red", (255,0,0))]:
            history = [dict(role="user", content=[self.image(rgb), dict(type="text", text="Remember this.")]),
                       dict(role="assistant", content="OK."),
                       dict(role="user", content="What color is the image? Reply with the color only.")]
            result = json.load(self.request(history))
            self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            count = result["usage"]["prompt_tokens"]
            if total is not None:
                self.assertEqual(count, total)
            total = count
            self.assertIn(color, result["choices"][0]["message"]["content"].lower())
        for part in [dict(type="input_audio", input_audio=dict(format="wav", data="")),
                     dict(type="image_url", image_url=dict(url="data:image/png;base64,iVBORw0KGgo="))]:
            self.assertEqual(self.request([dict(role="user", content=[part])]).status, 400)
        continuation = seed + [first["choices"][0]["message"], dict(role="user", content="Repeat the word.")]
        resumed = json.load(self.request(continuation))
        self.assertGreater(resumed["usage"]["prompt_tokens_details"]["cached_tokens"], 0)


class PrefixRetention(unittest.TestCase):
    def worker(self, budget):
        worker = serve.Worker("--prepared", "--fast-head", f"--prefix-cache-mib={budget}")
        self.addCleanup(worker.close)
        return worker

    def cached(self, worker, key, follow=False, tools=None):
        messages = [dict(role="user", content=key)]
        if follow:
            messages.extend([dict(role="assistant", content="OK"), dict(role="user", content="Continue.")])
        payload, _ = render(dict(messages=messages, tools=tools, max_tokens=1))
        with worker.turn(payload) as lines:
            start, *rest = list(lines)
        self.assertTrue(rest[-1].startswith("done "))
        return int(start.split()[2])

    def test_long_prompt_branches(self):
        def turn(worker, document, field):
            request, _ = render(dict(messages=[dict(role="user", content=document + field)], max_tokens=6))
            with worker.turn(request) as lines:
                start, *body = lines
            count, reused = map(int, start.split()[1:])
            self.assertTrue(body[-1].startswith("done "))
            return count, reused, body

        # Compare every emitted piece with a fresh prefill. A late edit can
        # reuse only complete blocks, even after the branch has itself run.
        document = "Records:" + " record" * 4210 + " Reply with just the following word: "
        trials = [(document, "OPAL"), (document, "LIME"), (document, "ONYX"),
                  ("Edited " + document, "ROSE")]
        reference = self.worker(0)
        expected = [turn(reference, *case) for case in trials]
        self.assertTrue(all(count >= 4096 and hit == 0 for count, hit, _ in expected))
        reference.close()
        for budget, flags in [(64, ()), (64, ("--no-tail-checkpoint",)), (1, ())]:
            with self.subTest(budget=budget, flags=flags):
                worker = serve.Worker("--prepared", "--fast-head", f"--prefix-cache-mib={budget}", *flags)
                self.addCleanup(worker.close)
                for i, (case, (count, _, body)) in enumerate(zip(trials, expected)):
                    hit = (count - 1) // 512 * 512 if budget == 64 and not flags and i in (1, 2) else 0
                    self.assertEqual(turn(worker, *case), (count, hit, body))
                worker.close()

    def test_entry_limit(self):
        worker = self.worker(256)
        for index in range(17):
            self.assertEqual(self.cached(worker, f"Record {index}"), 0)
        self.assertGreater(self.cached(worker, "Record 0", True), 0)
        self.assertEqual(self.cached(worker, "Another record"), 0)
        self.assertEqual(self.cached(worker, "Record 1", True), 0)
        self.assertGreater(self.cached(worker, "Record 3", True), 0)

    def test_shared_restore_counts_toward_entry_limit(self):
        worker = self.worker(256)
        tools = [dict(type="function", function=dict(name="count", description=" count" * 600))]
        self.assertEqual(self.cached(worker, "First", tools=tools), 0)
        # One checkpoint, the first prompt and 14 parked chats fill 16 slots.
        for index in range(15):
            self.assertEqual(self.cached(worker, f"Other {index}"), 0)
        self.assertEqual(self.cached(worker, "Second", tools=tools), 512)
        # Retaining the checkpoint must have evicted the oldest full prompt.
        self.assertEqual(self.cached(worker, "First", True, tools), 512)

    def test_budget_and_worker_isolation(self):
        key = "Unrelated info." + " note" * 520
        worker = self.worker(1)
        self.cached(worker, key)
        self.cached(worker, "Different")
        self.assertEqual(self.cached(worker, key, True), 0)
        worker.close()
        worker = self.worker(0)
        self.cached(worker, "Blue")
        self.assertGreater(self.cached(worker, "Blue", True), 0)
        self.cached(worker, "Green")
        self.cached(worker, "Orange")
        self.assertEqual(self.cached(worker, "Green", True), 0)
        worker.close()

    def test_tool_template_and_worker_restart(self):
        worker = self.worker(256)
        tools = [dict(type="function", function=dict(name="count", description=" count" * 600))]
        self.assertEqual(self.cached(worker, "First", tools=tools), 0)
        self.assertEqual(self.cached(worker, "Second", tools=tools), 512)
        tools[0]["function"]["name"] = "sum"
        self.assertEqual(self.cached(worker, "Third", tools=tools), 0)
        worker.close()
        self.assertEqual(self.cached(worker, "Fourth", tools=tools), 0)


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

"""Embedding transport checks without Metal, model files or a network connection."""
import base64
from concurrent.futures import ThreadPoolExecutor
import threading
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import embeddings
import serve


class FakeWorker:
    def __init__(self):
        self.seen = []

    @contextmanager
    def turn(self, request):
        self.seen.append(request)
        count = len(self.seen)
        result = dict(tokens=count, embedding=[float(count)] + [0.] * 767)
        yield iter(["done " + json.dumps(result)])


class Embeddings(unittest.TestCase):
    def test_retrieval_formats(self):
        for mode, prefix in [
            ("raw", ""), ("query", "task: search result | query: "),
            ("code-query", "task: code retrieval | query: "),
            ("document", "title: none | text: "),
        ]:
            with self.subTest(mode=mode):
                worker = FakeWorker()
                text = "  पुणे\n"
                embeddings.embed(worker, embeddings.cli_input(text, None, mode))
                self.assertEqual(worker.seen, [dict(text=prefix + text)])

    def test_document_batch_preserves_titles_and_order(self):
        values = [{"title": "Alpha", "text": "one"}, "two", {"text": "три", "title": "Β"}]
        replies = [dict(tokens=1, embedding=[float(i)] * 768) for i in range(3)]
        with patch("embeddings.text_batch", return_value=replies) as batch:
            worker = FakeWorker()
            embeddings.embed(worker, dict(model=embeddings.MODEL, mode="document", input=values))
            batch.assert_called_once_with(worker, ["title: Alpha | text: one",
                                                   "title: none | text: two",
                                                   "title: Β | text: три"])

    def test_retrieval_rejections_precede_worker(self):
        worker = FakeWorker()
        for mode, invalid in [
            (None, "x"), ([], "x"), ("search", "x"), ("query", ""),
            ("document", {"title": "Only"}), ("query", {"text": "x", "title": "y"}),
            ("raw", {"text": "x", "title": "y"}), ("document", {"title": "  ", "text": "x"}),
            ("document", {"title": 1, "text": "x"}), ("document", {"image": "/9j/"}),
            ("code-query", {"image": "/9j/", "text": "x"}),
            ("query", "x" * embeddings.MAX_TEXT),
            ("document", {"title": "é" * (embeddings.MAX_TEXT // 2), "text": "x"}),
        ]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                embeddings.embed(worker, dict(model=embeddings.MODEL, mode=mode, input=["ok", invalid]))
        self.assertEqual(worker.seen, [])

    def test_queue_uses_formatted_size(self):
        worker = FakeWorker()
        prefix = "task: search result | query: "
        text = "x" * (512 - len(prefix))
        with patch.object(embeddings.TextQueue, "submit",
                          return_value=dict(tokens=1, embedding=[0.] * 768)) as submit:
            queue = embeddings.TextQueue(worker, None)
            for value in (text, text+"x"):
                embeddings.embed(worker, dict(model=embeddings.MODEL, mode="query", input=value), queue)
            submit.assert_called_once_with(prefix + text)
        self.assertEqual(worker.seen, [dict(text=prefix + text + "x")])

    def test_order_format_and_accounting(self):
        worker = FakeWorker()
        image = base64.b64encode(b"\xff\xd8\xff").decode()
        rows = ["hello", dict(text="source", image=image), dict(image=image)]
        body = dict(model=embeddings.MODEL, input=rows, encoding_format="base64", dimensions=768)
        response = embeddings.embed(worker, body)
        self.assertEqual(worker.seen, [dict(text="hello"), rows[1], dict(text="", image=image)])
        self.assertEqual(response["usage"], dict(prompt_tokens=6, total_tokens=6))
        for index, row in enumerate(response["data"]):
            self.assertEqual(row["index"], index)
            vector = struct.unpack("<768f", base64.b64decode(row["embedding"]))
            self.assertEqual(vector[0], index+1)
        self.assertEqual(len(response["data"]), 3)

    def test_validate_before_dispatch(self):
        worker = FakeWorker()
        body = dict(model=embeddings.MODEL, input="hi")
        for invalid in (None, "", [], [1], ["x"] * 33, "\u20ac" * 44000, {},
                        ["valid", {"image": "/etc/hosts"}], {"image": "https://example.org"},
                        {"image": "bm90YW5pbWFnZQ=="}, {"text": "abc", "path": "local.png"}):
            with self.subTest(value=type(invalid)):
                self.assertRaises(ValueError, embeddings.embed, worker, dict(body, input=invalid))
        for change in (dict(model=serve.MODEL), dict(dimensions=256), dict(encoding_format="int8"),
                       dict(truncate=True)):
            self.assertRaises(ValueError, embeddings.embed, worker, dict(body, **change))
        self.assertEqual(worker.seen, [])

    def test_invalid_worker_output(self):
        class BadWorker:
            @contextmanager
            def turn(self, request):
                yield iter([self.line])
        worker = BadWorker()
        body = dict(model=embeddings.MODEL, input="hello")
        for vector in ([1.0], [float("nan")] * 768):
            worker.line = "done " + json.dumps(dict(tokens=1, embedding=vector))
            self.assertRaises(RuntimeError, embeddings.embed, worker, body)
        worker.line = "error Invalid or oversized image"
        self.assertRaisesRegex(ValueError, "Invalid or oversized image", embeddings.embed, worker, body)

    def test_serialized_vectors(self):
        @contextmanager
        def turn(request):
            yield iter(["done " + line])

        worker = FakeWorker()
        worker.turn = turn
        body = dict(model=embeddings.MODEL, input="hi")
        vector = "[1.234567e-5,-2.0e+0," + "0," * 765 + "0]"
        for line in ('{"tokens":3,"embedding":' + vector + '}',
                     '{"embedding":' + vector + ',"tokens":3}'):
            raw = embeddings.embed(worker, body, as_json=True)
            self.assertIn(vector.encode(), raw)
            self.assertEqual(json.loads(raw), embeddings.embed(worker, body))
            b64 = dict(body, encoding_format="base64")
            self.assertEqual(json.loads(embeddings.embed(worker, b64, as_json=True)), embeddings.embed(worker, b64))
        line = "[" + line + "," + line + "]"
        batch = dict(body, input=["one", "two"])
        self.assertEqual(json.loads(embeddings.embed(worker, batch, as_json=True)), embeddings.embed(worker, batch))
        line = json.dumps(dict(embedding=[0.] * 768, tokens=2, vector_json="[123]", extra=[1]))
        self.assertEqual(json.loads(embeddings.embed(worker, body, as_json=True)), embeddings.embed(worker, body))
        for line in (json.dumps(dict(embedding=[float("nan")] * 768, tokens=3)),
                     json.dumps(dict(embedding=[0.] * 767, tokens=3)),
                     json.dumps(dict(embedding=[0.] * 768, tokens=None))):
            with self.assertRaises(RuntimeError):
                embeddings.embed(worker, body, as_json=True)

    def test_embedding_connection_reauthenticates_and_closes_on_error(self):
        worker, fake = serve.EmbeddingWorker(), FakeWorker()
        with serve.Server(embeddings=worker, embeddings_only=True) as server, patch.object(worker, "turn", fake.turn):
            thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            thread.start()
            client = http.client.HTTPConnection(*server.server_address, timeout=3)
            auth = {"Authorization": "Bearer " + server.key}

            def post(text, headers, status):
                data = json.dumps(dict(model=embeddings.MODEL, input=text))
                client.request("POST", embeddings.ROUTE, data, headers)
                with client.getresponse() as response:
                    self.assertEqual(response.status, status)
                    return json.load(response)

            try:
                self.assertEqual(post("one", auth, 200)["usage"]["total_tokens"], 1)
                first = client.sock
                self.assertIsNotNone(first)
                self.assertEqual(post("two", dict(auth, Connection="keep-alive"), 200)["usage"]["total_tokens"], 2)
                self.assertIs(client.sock, first)
                post("unauthorized", {}, 401)
                self.assertIsNone(client.sock)
                post("three", dict(auth, Connection="close"), 200)
                self.assertIsNone(client.sock)
                post("four", auth, 200)
                post("", auth, 400)
                self.assertIsNone(client.sock)
                self.assertEqual(fake.seen, [dict(text=x) for x in ("one", "two", "three", "four")])
            finally:
                client.close()
                server.shutdown()
                thread.join()

    def test_active_and_idle_encoder(self):
        worker = serve.EmbeddingWorker()
        worker.proc = object()
        with patch.object(worker, "close") as close, patch("serve.time.monotonic", return_value=1000):
            worker.last_finished = 401
            worker.reclaim()
            worker.last_finished = 400
            with worker.lock:
                worker.reclaim()
            with worker.index_lock:
                worker.reclaim()
            close.assert_not_called()
            worker.reclaim()
            close.assert_called_once()

    def test_single_request_skips_collection_window(self):
        worker = FakeWorker()
        worker.lock = threading.Lock()
        worker.index_lock = threading.Lock()
        queue = embeddings.TextQueue(worker, None)
        with patch("embeddings.select.select", return_value=([], [], [])), \
             patch.object(queue.condition, "wait_for") as waiting:
            self.assertEqual(queue.submit("single")["tokens"], 1)
            waiting.assert_not_called()

    def test_indexing_allows_collection_window(self):
        worker = serve.EmbeddingWorker()
        queue = embeddings.TextQueue(worker, None)
        with worker.index_lock, patch.object(queue.condition, "wait_for") as wait, \
             patch("embeddings.text_batch", return_value=["reply"]):
            self.assertEqual(queue.submit("single"), "reply")
            wait.assert_called_once()
            self.assertEqual(wait.call_args.kwargs["timeout"], 0.0005)

    def test_grouped_callers_get_their_own_result_or_error(self):
        worker = serve.EmbeddingWorker()
        queue = embeddings.TextQueue(worker, None)
        condition_wait = queue.condition.wait_for

        # Let all four handlers reach the collection window, independent of CPU load.
        def wait_for_four(predicate, timeout):
            self.assertEqual(timeout, 0.0005)
            self.assertTrue(condition_wait(predicate, timeout=5))

        with patch("embeddings.select.select", return_value=([1], [], [])), \
             patch.object(queue.condition, "wait_for", side_effect=wait_for_four), \
             ThreadPoolExecutor(4) as pool:
            with patch("embeddings.text_batch", side_effect=lambda worker, texts: texts) as batch:
                texts = ["a", "b", "c", "d"]
                self.assertEqual(list(pool.map(queue.submit, texts)), texts)
                batch.assert_called_once()
            with patch("embeddings.text_batch", side_effect=RuntimeError("stopped")):
                failed = [pool.submit(queue.submit, text) for text in texts]
                for future in failed:
                    with self.assertRaisesRegex(RuntimeError, "stopped"):
                        future.result(timeout=5)
        self.assertEqual(queue.pending, [])

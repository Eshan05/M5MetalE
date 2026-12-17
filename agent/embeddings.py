"""OpenAI-shaped embedding requests plus an optional inline image per item."""
import base64
from concurrent.futures import Future
import json
import math
from pathlib import Path
import select
import struct
import threading

from protocol import compact, require

MODEL = "embeddinggemma-2:440m"
ROUTE = "/v1/embeddings"
MAX_BODY = 12 * 1024 * 1024
MAX_IMAGE = 8 * 1024 * 1024
MAX_TEXT = 131072
_VECTOR_JSON = object()  # Internal only, never accepted from worker JSON.
QUERY_PREFIXES = {
    "query": "task: search result | query: ",
    "code-query": "task: code retrieval | query: ",
}
MODES = ("raw", *QUERY_PREFIXES, "document")


def item(value, mode):
    if isinstance(value, str):
        value = {"text": value}
    require(isinstance(value, dict) and not value.keys() - {"text", "image", "title"},
            "Expected a string or an object with text and/or inline image")
    text = value.get("text", "")
    require(isinstance(text, str), "Invalid text")
    require(text or "image" in value, "Empty embedding input")
    require(mode == "raw" or "image" not in value, "Use raw mode for images")
    require(mode == "document" or "title" not in value, "Only document mode accepts a title")
    # Format before checking byte limits and queue eligibility. The worker counts
    # the resulting tokens, including the checkpoint's prompt and any title.
    if mode == "document":
        title = value.get("title", "none")
        require(isinstance(title, str) and title.strip(), "Expected a nonempty document title")
        text = f"title: {title} | text: {text}"
    elif mode in QUERY_PREFIXES:
        text = QUERY_PREFIXES[mode] + text
    require(len(text.encode()) <= MAX_TEXT, "Oversized embedding text")
    result = dict(text=text)
    if "image" in value:
        image = value["image"]
        require(isinstance(image, str) and 0 < len(image) <= 4*((MAX_IMAGE+2)//3),
                "Expected inline base64 image")
        try:
            data = base64.b64decode(image, validate=True)
        except ValueError:
            raise ValueError("Invalid base64 image") from None
        require(len(data) <= MAX_IMAGE and data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")),
                "Use a PNG or JPEG of at most 8 MiB")
        result["image"] = base64.b64encode(data).decode("ascii")
    return result


def infer(worker, request):
    with worker.turn(request) as lines:
        line = next(lines)
        if line.startswith("error "):
            raise ValueError(line[6:])
        if not line.startswith("done "):
            raise RuntimeError("Invalid embedding response")
        reply = json.loads(line[5:])
        # A single worker reply contains exactly one array. Keep its decimal
        # representation for HTTP after the same vector checks as the CLI.
        if (isinstance(reply, dict) and isinstance(reply.get("embedding"), list)
                and line.count("[") == line.count("]") == 1):
            reply[_VECTOR_JSON] = line[line.index("["):line.index("]") + 1]
        return reply


def text_batch(worker, texts):
    if len(texts) == 1:
        return [infer(worker, {"text": texts[0]})]
    rows = infer(worker, {"texts": texts})
    if not isinstance(rows, list) or len(rows) != len(texts):
        raise RuntimeError("Incomplete embedding batch")
    return rows


class TextQueue:
    """A short-lived group of independent, bounded single-text HTTP requests.

    The first handler owns the pipe turn. Followers wait on their own result,
    without holding the worker lock or sharing a response buffer.
    """
    def __init__(self, worker, listener):
        self.worker = worker
        self.listener = listener
        self.condition = threading.Condition()
        self.pending = []

    def submit(self, text):
        result = Future()
        with self.condition:
            self.pending.append((text, result))
            leader = len(self.pending) == 1
            if leader:
                # An idle worker and empty accept queue indicate a lone caller.
                # Only allow a collection window on evidence of contention.
                if (self.worker.lock.locked() or self.worker.index_lock.locked()
                        or select.select([self.listener], [], [], 0)[0]):
                    self.condition.wait_for(lambda: len(self.pending) >= 4, timeout=0.0005)
                group, self.pending = self.pending, []
            elif len(self.pending) == 4:
                self.condition.notify()
        if leader:
            try:
                rows = text_batch(self.worker, [entry[0] for entry in group])
            except Exception as exc:
                for _, future in group:
                    future.set_exception(exc)
            else:
                for (_, future), row in zip(group, rows, strict=True):
                    future.set_result(row)
        return result.result()


def responses(worker, requests, queue):
    if len(requests) == 1:
        request = requests[0]
        # Only join small, prevalidated inputs. Even byte fallback fits the
        # model context, so an over-limit request cannot fail another client.
        if queue and "image" not in request and len(request["text"].encode()) <= 512:
            return [queue.submit(request["text"])]
    if all("image" not in request for request in requests):
        return text_batch(worker, [request["text"] for request in requests])
    return [infer(worker, request) for request in requests]


def embed(worker, body, queue=None, *, as_json=False):
    require(isinstance(body, dict) and body.get("model") == MODEL, f"Expected model {MODEL}")
    require(not body.keys() - {"input", "model", "mode", "encoding_format", "dimensions", "user"},
            "Unsupported embedding parameter")
    mode = body.get("mode", "raw")
    require(mode in MODES, "Expected embedding mode " + ", ".join(MODES))
    fmt = body.get("encoding_format", "float")
    require(fmt in ("float", "base64"), "Expected float or base64 encoding")
    require(body.get("dimensions", 768) == 768, "Only 768 dimensions are supported")
    values = body.get("input")
    if not isinstance(values, list):
        values = [values]
    require(1 <= len(values) <= 32, "Expected 1–32 inputs")
    requests = [item(value, mode) for value in values]
    rows, total = [], 0
    vector_json = None
    for index, reply in enumerate(responses(worker, requests, queue)):
        vector = reply["embedding"]
        if not isinstance(vector, list) or len(vector) != 768 or not all(map(math.isfinite, vector)):
            raise RuntimeError("Invalid embedding vector")
        if fmt == "base64":
            vector = base64.b64encode(struct.pack("<768f", *vector)).decode("ascii")
        elif as_json and len(requests) == 1:
            vector_json = reply.get(_VECTOR_JSON)
        rows.append(dict(object="embedding", index=index, embedding=vector))
        if type(reply["tokens"]) is not int or reply["tokens"] <= 0:
            raise RuntimeError("Invalid embedding token count")
        total += reply["tokens"]
    result = dict(object="list", data=rows, model=MODEL, usage=dict(prompt_tokens=total, total_tokens=total))
    if not as_json:
        return result
    if vector_json is None:
        return compact(result).encode()
    # The envelope contains only server constants and integer counts.
    rows[0]["embedding"] = None
    prefix, suffix = compact(result).split("null")
    return (prefix + vector_json + suffix).encode()


def cli_input(text, image, mode="raw", title=None):
    value = {"text": text}
    if title is not None:
        value["title"] = title
    if image:
        require(mode == "raw", "Use raw mode for images")
        with Path(image).open("rb") as f:
            data = f.read(MAX_IMAGE+1)
        require(len(data) <= MAX_IMAGE, "Image exceeds 8 MiB")
        value["image"] = base64.b64encode(data).decode("ascii")
    return dict(model=MODEL, input=value, mode=mode)

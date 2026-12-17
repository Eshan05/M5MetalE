"""LFM3 Omni text and function-call format. Only trusted template pieces contain control IDs."""
import base64
import codecs
import json
import re
import uuid


def require(ok, why):
    if not ok:
        raise ValueError(why)


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def content(message):
    value = message.get("content")
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    require(isinstance(value, list) and all(part.get("type") == "text" for part in value),
            "Only text messages and text tool results are supported")
    return "".join(part["text"] for part in value)


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", value),
            "Invalid tool or parameter name")
    return value


def tool_description(fn):
    # The checkpoint template lists function objects with spaced JSON. API-only
    # metadata (e.g. strict) is not part of the model's function description.
    def ordered(obj, fields):
        return {k: obj[k] for k in [*fields, *sorted(obj.keys() - set(fields))] if k in obj}

    desc = {"name": fn["name"]}
    if fn.get("description"):
        desc["description"] = fn["description"]
    schema = ordered(fn.get("parameters", {}), ["type", "$defs", "items", "required", "properties"])
    if "properties" in schema:
        fields = ["anyOf", "type", "items", "description", "enum", "properties", "required"]
        schema["properties"] = {k: ordered(v, fields) for k, v in schema["properties"].items()}
    desc["parameters"] = schema
    return json.dumps(desc, ensure_ascii=False, allow_nan=False)


def render(body, *, attachments=None, responses=False):
    """Translate chat messages to literal strings interleaved with tokenizer control IDs."""
    messages = body["messages"]
    require(isinstance(messages, list) and messages, "Expected messages")
    limit = body.get("max_completion_tokens", body.get("max_tokens", 2048))
    require(type(limit) is int and 0 < limit <= 32768, "Invalid token budget")
    require(body.get("n", 1) == 1 and not body.get("stop") and not body.get("response_format"),
            "Only single, plain-text completions with model stop tokens are supported")
    require(body.get("temperature") in (0, None) and body.get("top_p") in (None, 1),
            "Only greedy decoding is supported")
    choice = body.get("tool_choice", "auto")
    require(choice in ("auto", "none"), "Unsupported tool_choice")
    tools = {}
    for tool in body.get("tools") or []:
        require(tool["type"] == "function", "Only function tools are supported")
        fn = tool["function"]
        name = identifier(fn["name"])
        require(name not in tools, "Duplicate tool")
        tools[name] = fn
    if choice == "none":
        tools.clear()
    pieces = []
    system = []
    for m in messages:
        if m["role"] not in ("system", "developer"):
            break
        system.append(content(m))
    if system or tools:
        pieces.extend([124899, "system\n", "\n\n".join(system)])
        if tools:
            pieces.extend(["\n\n" if system else "", 125017, "\n" + "\n".join(map(tool_description, tools.values())) + "\n", 125018])
        pieces.extend([124900, "\n"])
    pending = set()
    for message in messages[len(system):]:
        role = message["role"]
        if responses and role in ("developer", "system"):
            require(not pending, "Missing tool result")
            pieces.extend([124899, "system\n", content(message), 124900, "\n"])
            continue
        require(role in ("user", "assistant", "tool"), "Unexpected message role")
        pieces.extend([124899, role + "\n"])
        tool_parts = responses and role == "tool"
        if (role == "user" or tool_parts) and attachments is not None and isinstance(message.get("content"), list):
            if tool_parts:
                call_id = message["tool_call_id"]
                require(call_id in pending, "Unmatched tool result")
                pending.remove(call_id)
                pieces.extend([125025, "\n"])
            else:
                require(not pending and not message.get("tool_calls"), "Unexpected user turn")
            # Offsets refer to the trusted template, never to marker strings in user text.
            # Merge adjacent text before BPE, just as in a text-only request.
            texts = []
            for part in message["content"]:
                if part["type"] == "text":
                    require(isinstance(part["text"], str), "Expected text")
                    texts.append(part["text"])
                else:
                    if texts:
                        pieces.append("".join(texts))
                        texts.clear()
                    require(len(attachments) < 64, "At most 64 attachments per request")
                    attachments.append((len(pieces), part))
            if texts:
                pieces.append("".join(texts))
            if tool_parts:
                pieces.extend(["\n", 125026])
            pieces.extend([124900, "\n"])
            continue
        text = content(message)
        if role == "tool":
            call_id = message["tool_call_id"]
            require(call_id in pending, "Unmatched tool result")
            pending.remove(call_id)
            pieces.extend([125025, "\n" + text + "\n", 125026])
        else:
            require(not pending, "Missing tool result")
            if role == "assistant":
                pieces.extend([124901, 124902])
            pieces.append(text)
            for index, call in enumerate(message.get("tool_calls") or []):
                require(role == "assistant" and call["id"] not in pending, "Invalid tool history")
                pending.add(call["id"])
                fn = call["function"]
                args = json.loads(fn["arguments"])
                if index:
                    pieces.append("\n\n")
                pieces.extend([125019, "\n", 125021, identifier(fn["name"]) + ">\n"])
                for k, v in args.items():
                    value = v if isinstance(v, str) else compact(v)
                    pieces.extend([125023, identifier(k) + ">\n" + value + "\n", 125024, "\n"])
                pieces.extend([125022, "\n", 125020])
        pieces.extend([124900, "\n"])
    require(not pending, "Missing tool result")
    pieces.extend([124899, "assistant\n", 124901, 124902])
    return {"pieces": pieces, "limit": limit}, tools


def argument(value, spec):
    kind = spec.get("type")
    if kind in (None, "string") or (isinstance(kind, list) and "string" in kind):
        return value
    data = json.loads(value)
    kinds = {"integer": (int,), "number": (int, float), "boolean": (bool,),
             "array": (list,), "object": (dict,), "null": (type(None),)}
    allowed = kind if isinstance(kind, list) else [kind]
    require(any(type(data) in kinds.get(k, ()) for k in allowed), "Wrong parameter type")
    return data


class Decoder:
    """Control tokens delimit calls. Text that looks like XML stays plain text."""
    def __init__(self, tools):
        self.tools = tools
        self.calls = []
        self.utf8 = codecs.getincrementaldecoder("utf8")("replace")
        self.state = "text"
        self.buf = ""

    def push(self, line):
        tag, data = line.split(" ", 1)
        if tag == "bytes":
            s = self.utf8.decode(base64.b64decode(data))
            if self.state == "text":
                return s
            if self.state != "thinking":
                self.buf += s
            return ""
        require(tag == "control", "Bad worker response")
        token = int(data)
        part, self.buf = self.buf, ""
        if self.state == "thinking":
            if token == 124902:
                self.state = "text"
        elif self.state == "text" and token == 124901:
            self.state = "thinking"
        elif self.state == "text" and token == 124902:
            pass
        elif self.state == "text" and token == 125019:
            self.state = "call"
        elif self.state == "call" and token == 125021 and not part.strip():
            self.state = "name"
        elif self.state in ("name", "between") and token in (125023, 125022):
            if self.state == "name":
                require(part.strip().endswith(">"), "Malformed function")
                self.name = part.strip()[:-1]
                require(self.name in self.tools, "Model requested an unavailable tool")
                self.schema = self.tools[self.name].get("parameters", {})
                self.args = {}
            else:
                require(not part.strip(), "Invalid tool syntax")
            self.state = "parameter" if token == 125023 else "end"
        elif self.state == "parameter" and token == 125024:
            key, sep, value = part.partition(">")
            key = identifier(key.strip())
            require(sep and key not in self.args, "Invalid parameter")
            props = self.schema.get("properties", {})
            require(key in props or self.schema.get("additionalProperties", not props),
                    "Undeclared tool parameter")
            self.args[key] = argument(value.removeprefix("\n").removesuffix("\n"), props.get(key, {}))
            self.state = "between"
        elif self.state == "end" and token == 125020 and not part.strip():
            require(set(self.schema.get("required", [])) <= self.args.keys(), "Missing required parameter")
            self.calls.append(dict(id="call_" + uuid.uuid4().hex, type="function",
                                   function=dict(name=self.name, arguments=compact(self.args))))
            self.state = "text"
        else:
            raise ValueError("Malformed model output")
        return ""

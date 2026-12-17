"""Stateless streaming Responses subset used by Codex app-server."""
import json
import re
import time
import uuid

from protocol import compact, identifier, require

SLUG = "lfm3-omni"
ROUTE = "/v1/responses"


# Codex wraps an inline clip in path hints. With native features present the
# path can send the model looking for a file instead of listening to speech.
_AUDIO_TAG = re.compile(r'<audio name=\[Audio #\d+\] path="([^"\n]+)">')
_VOICE_REF = re.compile(r'\[File: Voice; ref=(file_[\da-f-]+)\]\s*')
_CONTEXT = re.compile(r'<t3_context version="1">\s*<context kind="file" id="(file_[\da-f-]+)">\s*'
                      r'name: (recording-\d+\.wav)\s*mimeType: audio/wav\s*sizeBytes: \d+\s*'
                      r'attachmentId: ([\da-f-]+-wav)\s*</context>\s*</t3_context>\s*')


def compacted_voice(text):
    # A compacted Codex history can retain the file card without the clip.
    # Only recognize a standalone T3 recording card. Keep user prose intact.
    ref = _VOICE_REF.match(text)
    card = ref and _CONTEXT.match(text, ref.end())
    if not card or card[1] != ref[1]:
        return False
    return bool(re.fullmatch(r'\[Attached file "' + re.escape(card[2]) +
                             r'" is saved at: /[^\n]+/' + re.escape(card[3]) + r'\.wav\]', text[card.end():].strip()))


def voice_parts(content, *, latest=False):
    """Remove only matching transport metadata for an embedded Codex recording."""
    if (not latest and len(content) == 1 and content[0].get("type") == "input_text"
            and compacted_voice(content[0]["text"])):
        return [dict(type="input_text", text="[Earlier voice message omitted during compaction.]")]
    items = []
    voice = False
    skip_end = False
    for i, part in enumerate(content):
        if skip_end:
            skip_end = False
            continue
        if part.get("type") != "input_audio" or not items or i + 1 >= len(content):
            items.append(part)
            continue
        before, after = items[-1], content[i + 1]
        tag = _AUDIO_TAG.fullmatch(before.get("text", ""))
        if (not tag or before.get("type") != "input_text" or after.get("type") != "input_text"
                or after.get("text") != "</audio>"):
            items.append(part)
            continue
        items.pop()
        skip_end = True
        if items and items[-1].get("type") == "input_text":
            text = items[-1]["text"]
            match = _CONTEXT.search(text)
            if match and tag[1].endswith("/" + match[3] + ".wav"):
                suffix = f'[Attached file "{match[2]}" is saved at: {tag[1]}]'
                if text[match.end():].strip() == suffix:
                    prefix = text[:match.start()]
                    prefix = _VOICE_REF.sub(lambda m: "" if m[1] == match[1] else m[0], prefix)
                    items[-1] = dict(type="input_text", text=prefix)
                    voice = True
        items.append(part)
    if voice and latest:
        # Repeating an identical instruction after every clip steers LFM3
        # toward the previous answer, especially after Codex compaction.
        items.insert(0, dict(type="input_text", text="New voice message. Answer what the user asks in this audio:"))
    return items


def parts(content, *, user=False, latest=False, tool=False):
    if isinstance(content, str):
        return [dict(type="text", text=content)]
    require(isinstance(content, list), "Expected message parts")
    result = []
    for part in voice_parts(content, latest=latest) if user and not tool else content:
        kind = part["type"]
        if kind in ("input_text", "output_text"):
            require(isinstance(part["text"], str), "Expected text")
            result.append(dict(type="text", text=part["text"]))
        elif user and kind == "input_image":
            result.append(dict(type="image_url", image_url=dict(url=part["image_url"])))
        elif user and kind == "input_audio":
            if "audio_url" in part:
                mime, _, data = part["audio_url"].partition(",")
                require(mime in ("data:audio/wav;base64", "data:audio/x-wav;base64"), "Expected inline WAV")
                audio = dict(format="wav", data=data)
            else:
                audio = part["input_audio"]
            result.append(dict(type="input_audio", input_audio=audio))
        else:
            raise ValueError("Unsupported Responses content")
    return result


def functions(groups):
    # Keep the original API identity separate from the name shown to LFM.
    mapping = {}
    tools = []
    for group in groups:
        nested = group["type"] == "namespace"
        ns = identifier(group["name"]) if nested else None
        for tool in group["tools"] if nested else [group]:
            kind = tool["type"]
            require(kind in ("function", "custom"), "Only local function and custom tools are supported")
            name = identifier(tool["name"])
            alias = identifier(f"{ns}__{name}" if ns else name)
            require(alias not in mapping, "Ambiguous function name")
            mapping[alias] = (ns, name, kind)
            schema = tool.get("parameters") or {"type": "object", "properties": {}}
            if kind == "custom":
                schema = dict(type="object", required=["input"], properties={"input": {"type": "string"}})
            tools.append(dict(type="function", function=dict(name=alias,
                              description=tool.get("description", ""), parameters=schema)))
    return tools, mapping


def translate(body, model):
    require(body.get("model") == SLUG and body.get("stream") is True, "Expected a streaming LFM3 request")
    require(not any(body.get(k) for k in ("previous_response_id", "conversation", "store", "background")),
            "Send complete history without server storage")
    require((body.get("text") or {}).get("format", {}).get("type", "text") == "text", "Only plain text output")
    tools, mapping = functions(body.get("tools", []))
    messages = []
    if body.get("instructions"):
        messages.append(dict(role="system", content=body["instructions"]))
    items = body["input"]
    if isinstance(items, str):
        items = [dict(role="user", content=items)]
    require(isinstance(items, list) and items, "Expected full input")
    last_user = next((i for i in reversed(range(len(items))) if items[i].get("role") == "user"), None)
    for index, item in enumerate(items):
        kind = item.get("type", "message")
        if kind == "message":
            role = item["role"]
            require(role in ("user", "assistant", "developer", "system"), "Unexpected message role")
            content = parts(item["content"], user=role == "user", latest=index == last_user)
            messages.append(dict(role=role, content=content))
        elif kind in ("function_call", "custom_tool_call"):
            name = identifier(item["name"])
            if item.get("namespace"):
                name = identifier(identifier(item["namespace"]) + "__" + name)
            args = compact({"input": item["input"]}) if kind == "custom_tool_call" else item["arguments"]
            require(isinstance(json.loads(args), dict), "Invalid tool history")
            call = dict(id=identifier(item["call_id"]), function=dict(name=name, arguments=args))
            if not messages or messages[-1]["role"] != "assistant":
                messages.append(dict(role="assistant", content=""))
            messages[-1].setdefault("tool_calls", []).append(call)
        elif kind in ("function_call_output", "custom_tool_call_output"):
            output = parts(item["output"], user=True, tool=True)
            # Tool results can contain a view_image payload.
            messages.append(dict(role="tool", tool_call_id=identifier(item["call_id"]), content=output))
        else:
            raise ValueError("Unsupported Responses history item")
    return dict(model=model, messages=messages, tools=tools, tool_choice=body.get("tool_choice", "auto"),
                temperature=body.get("temperature"), top_p=body.get("top_p"), stream=True,
                max_tokens=body.get("max_output_tokens", 2048)), mapping


class Stream:
    def __init__(self, send, mapping):
        self.send = send
        self.mapping = mapping
        self.seq = 0
        self.text = []
        self.output = []
        self.response = dict(id="resp_" + uuid.uuid4().hex, object="response", created_at=int(time.time()),
                             model=SLUG, status="in_progress", output=self.output)

    def emit(self, kind, **fields):
        self.send(dict(type="response." + kind, sequence_number=self.seq, **fields))
        self.seq += 1

    def start(self):
        self.emit("created", response=self.response)
        self.emit("in_progress", response=self.response)

    def delta(self, text):
        if not self.text:
            self.message = dict(type="message", role="assistant", id="msg_" + uuid.uuid4().hex,
                                status="in_progress", content=[])
            self.emit("output_item.added", output_index=0, item=self.message)
            self.position = dict(item_id=self.message["id"], output_index=0, content_index=0)
            self.emit("content_part.added", **self.position, part=dict(type="output_text", text="", annotations=[]))
        self.text.append(text)
        self.emit("output_text.delta", **self.position, delta=text)

    def failed(self, message):
        self.emit("failed", response=dict(self.response, status="failed",
                                          error=dict(code="server_error", message=message)))

    def finish(self, calls, reason, usage):
        limited = reason == "length"
        if self.text:
            text = "".join(self.text)
            part = dict(type="output_text", text=text, annotations=[])
            self.emit("output_text.done", **self.position, text=text)
            self.emit("content_part.done", **self.position, part=part)
            self.output.append(dict(self.message, status="incomplete" if limited else "completed", content=[part]))
            self.emit("output_item.done", output_index=0, item=self.output[-1])
        for call in calls:
            fn = call["function"]
            ns, name, kind = self.mapping[fn["name"]]
            custom = kind == "custom"
            field = "input" if custom else "arguments"
            payload = json.loads(fn["arguments"])["input"] if custom else fn["arguments"]
            item = dict(type="custom_tool_call" if custom else "function_call", name=name,
                        id="fc_" + uuid.uuid4().hex, call_id=call["id"], status="in_progress")
            if ns:
                item["namespace"] = ns
            index = len(self.output)
            self.emit("output_item.added", output_index=index, item={**item, field: ""})
            action = "custom_tool_call_input" if custom else "function_call_arguments"
            self.emit(action + ".delta", item_id=item["id"], output_index=index, delta=payload)
            self.emit(action + ".done", item_id=item["id"], output_index=index, **{field: payload})
            self.output.append(dict(item, status="completed", **{field: payload}))
            self.emit("output_item.done", output_index=index, item=self.output[-1])
        stats = dict(input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                     total_tokens=usage["total_tokens"], input_tokens_details=usage["prompt_tokens_details"],
                     output_tokens_details=dict(reasoning_tokens=0))
        status = "incomplete" if limited else "completed"
        self.emit(status, response=dict(self.response, status=status, usage=stats,
                                       incomplete_details={"reason": "max_output_tokens"} if limited else None))

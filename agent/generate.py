"""OpenCode's local streamGenerateContent dialect. No external API client."""
import json

from protocol import compact, identifier, require


def inline(data):
    require(set(data) == {"mimeType", "data"} and isinstance(data["data"], str), "Expected inline media")
    mime, encoded = data["mimeType"], data["data"]
    if mime == "audio/wav":
        return dict(type="input_audio", input_audio=dict(format="wav", data=encoded))
    require(mime in ("image/png", "image/jpeg", "video/mp4", "video/quicktime"), "Unsupported attachment")
    kind = "image_url" if mime.startswith("image/") else "video_url"
    return {"type": kind, kind: {"url": f"data:{mime};base64,{encoded}"}}


def text(part):
    require(set(part) == {"text"} and isinstance(part["text"], str), "Expected text part")
    return part["text"]


def messages(body):
    if "systemInstruction" in body:
        yield dict(role="system", content="\n\n".join(map(text, body["systemInstruction"]["parts"])))
    pending = {}
    for turn in body["contents"]:
        role, parts = turn["role"], turn["parts"]
        require(role in ("user", "model") and isinstance(parts, list) and parts, "Invalid conversation")
        if role == "user" and "functionResponse" in parts[0]:
            for part in parts:
                require(set(part) == {"functionResponse"}, "Expected tool results")
                result = part["functionResponse"]
                key = identifier(result["id"])
                require(set(result) == {"id", "name", "response"} and key in pending and
                        pending.pop(key) == result["name"], "Unmatched tool result")
                content = result["response"]["content"]
                require(isinstance(content, str), "Only text tool results are supported")
                yield dict(role="tool", tool_call_id=key, content=content)
            continue
        require(not pending, "Missing tool result")
        if role == "user":
            yield dict(role="user", content=[
                inline(p["inlineData"]) if set(p) == {"inlineData"} else dict(type="text", text=text(p))
                for p in parts
            ])
            continue
        words, calls = [], []
        for part in parts:
            if "functionCall" not in part:
                words.append(text(part))
                continue
            require(part.keys() <= {"functionCall", "thoughtSignature"}, "Unexpected call part")
            call = part["functionCall"]
            key, name = identifier(call["id"]), identifier(call["name"])
            args = call.get("args", {})
            require(key not in pending and isinstance(args, dict), "Invalid function call")
            pending[key] = name
            calls.append(dict(id=key, type="function", function=dict(name=name, arguments=compact(args))))
        yield dict(role="assistant", content="".join(words), tool_calls=calls)
    require(not pending, "Missing tool result")


def translate(body, model):
    require(isinstance(body, dict) and body.keys() <= {
        "contents", "systemInstruction", "tools", "toolConfig", "generationConfig"
    } and isinstance(body.get("contents"), list) and body["contents"], "Invalid GenerateContent request")
    config = body.get("generationConfig", {})
    require(config.keys() <= {"maxOutputTokens", "temperature", "topP"}, "Unsupported generation settings")
    mode = "AUTO"
    if "toolConfig" in body:
        mode = body["toolConfig"]["functionCallingConfig"]["mode"]
        require(mode in ("AUTO", "NONE"), "Forced tools are unsupported")
    tools = []
    for group in body.get("tools", []):
        require(set(group) == {"functionDeclarations"}, "Only declared functions are supported")
        for fn in group["functionDeclarations"]:
            require(fn.keys() <= {"name", "description", "parametersJsonSchema"}, "Unsupported tool schema")
            tools.append(dict(type="function", function=dict(name=fn["name"], description=fn.get("description"),
                              parameters=fn.get("parametersJsonSchema", {}))))
    return dict(model=model, messages=list(messages(body)), tools=tools, tool_choice=mode.lower(),
                stream=True, max_tokens=config.get("maxOutputTokens", 2048),
                temperature=config.get("temperature"), top_p=config.get("topP"))


def event(parts, *, finish=None, usage=None):
    candidate = dict(index=0, content=dict(role="model", parts=parts))
    result = dict(candidates=[candidate])
    if finish is not None:
        candidate["finishReason"] = "MAX_TOKENS" if finish == "length" else "STOP"
        result["usageMetadata"] = dict(promptTokenCount=usage["prompt_tokens"],
                                       candidatesTokenCount=usage["completion_tokens"],
                                       totalTokenCount=usage["total_tokens"],
                                       cachedContentTokenCount=usage["prompt_tokens_details"]["cached_tokens"])
    return result


def final(calls, finish, usage):
    parts = [dict(functionCall=dict(id=c["id"], name=c["function"]["name"],
                                   args=json.loads(c["function"]["arguments"]))) for c in calls]
    return event(parts, finish=finish, usage=usage)

"""Real loopback checks for full-history media, against the packaged CLI."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from verify import check, file, serve, text

route = "chat/completions"


def user(*parts):
    return dict(role="user", content=[dict(type="text", text=p) if isinstance(p, str) else p for p in parts])


def image(name):
    return dict(type="image_url", image_url=dict(url="data:image/png;base64," + file(name)))


def audio(name):
    return dict(type="input_audio", input_audio=dict(format="wav", data=file(name)))


def video(name, sound=True):
    return dict(type="video_url", video_url=dict(url="data:video/mp4;base64," + file(name), soundtrack=sound))


def submit(api, messages, session="main", **options):
    body = dict(messages=messages, max_tokens=64)
    if session:
        body["cache_session"] = session
    return api(route, dict(body, **options))


def stats(reply):
    details = reply["usage"]["prompt_tokens_details"]
    check(details["cached_tokens"] == 0, "features were counted as KV hits")
    return details.get("visual_cache_hits"), details.get("visual_cache_misses")


square = user(image("shapes-512.png"), "What color is the square? Answer with only the color.")
movie = user(video("red-blue.mp4"), "What color is the background at the end of this video? Answer with only the color.")
turns = [user(audio("fox396.wav"), "Transcribe the audio. Output only the transcript."), square,
         user("What animal jumped over the lazy dog in the recording?"), user("What color was the square?"),
         user(audio("spoken-amount.wav"), image("invoice.png"), "Answer the spoken question about the invoice."),
         movie]


def conversation(api, enabled):
    history, records = [], []
    for turn, expected, counts in zip(turns, ("quick brown fox", "blue", "fox", "blue", "324", None),
                                      [(0,0), (0,1), (1,0), (1,0), (1,1), (2,4)], strict=True):
        history.append(turn)
        result = submit(api, history)
        check(stats(result) == (counts if enabled else (None, None)), "unexpected reuse in history")
        if expected:
            check(expected in text(result).lower(), "mixed conversation: " + text(result))
        records.append((result["choices"], result["usage"]["prompt_tokens"], result["usage"]["completion_tokens"]))
        history.append(result["choices"][0]["message"])
    # Track the long-history color miss independently from implementation parity.
    print(json.dumps(dict(case="long_history_movie", cache=enabled, expected="Blue", actual=text(result))))
    return records


def verify(full_movie):
    with serve("--serial") as api:
        api(route, dict(messages=[square]), code=400)
    with serve() as api:
        reference = conversation(api, False)
    with serve("--media-cache-mib", "32") as api:
        check(conversation(api, True) == reference, "cache changed replies, stops or token counts")
        check(text(submit(api, [movie])).strip().lower() == "blue", "standalone video")
        # No intervening answer contains the evidence. Editing the first video
        # in place, under the same namespace, must reverse the final answer.
        for media, question, answer in [
            (image("shapes-512.png"), "What color was the square in the first image? Answer with only the color.", "blue"),
            (audio("fox396.wav"), "What animal jumped over the lazy dog in the recording?", "fox"),
            (video("red-blue.mp4"), movie["content"][-1]["text"], "blue"),
            (video("blue-red.mp4"), movie["content"][-1]["text"], "red"),
        ]:
            history = [user(media, "Remember this for later."), dict(role="assistant", content="OK."), user(question)]
            check(answer in text(submit(api, history, "edit")).lower(), "history lost media")
        check(stats(submit(api, [square], None)) == (None, None), "implicit reuse")
        check(stats(submit(api, [square], "other")) == (0, 1), "cross-session reuse")
        check(stats(submit(api, [square], "other")) == (1, 0), "missing repeat")
        edited = user(image("shapes1024.png"), "Describe it briefly.")
        check(stats(submit(api, [edited], "other")) == (0, 1), "edited bytes hit cache")
        cross = api("media", dict(prompt="What color is the square?", image=file("shapes-512.png"),
                                  cache_session="other"))
        check(stats(cross) == (1, 0), "native reuse")
        with submit(api, [square], "other", stream=True, stream_options=dict(include_usage=True)) as r:
            stream = r.read().splitlines()
            rows = [json.loads(line[6:]) for line in stream if line.startswith(b"data: {")]
            check(b"data: [DONE]" in stream and stats(rows[-1]) == (1, 0), "stream usage")
        # The large invoice and multiple movies can evict the earliest entry.
        # Use the just-confirmed streaming hit as the warm control.
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(lambda key: submit(api, [square], key), ("other", "two", "three", "four")))
        check([stats(r) for r in replies] == [(1,0), (0,1), (0,1), (0,1)], "concurrent isolation")
        check(all(text(r).strip().lower() == "blue" for r in replies), "concurrent output")
        def soundtrack(sound):
            return submit(api, [user(video(full_movie, sound), "Transcribe the speech exactly.")], "film")
        spoken, muted, replay = soundtrack(True), soundtrack(False), soundtrack(True)
        check("quick brown fox" in text(spoken).lower() and text(spoken) == text(replay), "lost soundtrack")
        check("quick brown fox" not in text(muted).lower() and
              muted["usage"]["prompt_tokens"] < spoken["usage"]["prompt_tokens"], "stale soundtrack")
        check(stats(muted) == stats(replay) == (4, 0), "soundtrack affected frame reuse")
        # Identical visual content with different speech must rebuild audio.
        check(stats(submit(api, [square], "audio")) == (0, 1), "unexpected audio namespace hit")
        def mixed(name):
            return submit(api, [user(audio(name), image("shapes-512.png"), "Transcribe the audio exactly.")], "audio")
        first, second = mixed("fox396.wav"), mixed("ask-count.wav")
        check(stats(first) == stats(second) == (1, 0) and text(first) != text(second), "stale WAV")
        api(route, dict(messages=[square], cache_session=""), code=400)
        api(route, dict(messages=[square, user(" word"*32768)]), code=400)
        api(route, dict(messages=[user(dict(type="image_url", image_url={"url":"file:///etc/hosts"}))]), code=400)
        check(stats(submit(api, [square], "audio")) == (1, 0), "worker unavailable after rejected input")
    with serve("--media-cache-mib", "2") as api:
        # Exactly one 512x512 FP32 projection fits. A third request in
        # session A after session B must re-encode the same image.
        for session, expected in [("A", (0,1)), ("A", (1,0)), ("B", (0,1)), ("A", (0,1))]:
            reply = submit(api, [square], session)
            check(stats(reply) == expected and text(reply).strip().lower() == "blue", "LRU eviction")
    with serve("--media-cache-mib", "1") as api:
        for _ in range(2):
            check(stats(submit(api, [square])) == (0, 1), "oversized cache entry retained")
    print("HTTP media history and session checks passed")


if __name__ == "__main__":
    verify(Path(sys.argv[2]).resolve())

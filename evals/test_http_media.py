"""HTTP template and upload boundary checks without a running model."""
import base64
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import native
from protocol import render


def literal(text):
    return dict(type="text", text=text)


def picture(url):
    return dict(type="image_url", image_url=dict(url=url))


class MediaProtocol(unittest.TestCase):
    def test_template_order(self):
        parts = []
        image = picture("data:image/png;base64,AAA=")
        wave = dict(type="input_audio", input_audio=dict(format="wav", data="AAA="))
        user = dict(role="user", content=[literal("ab"), literal("cd"), image, wave, literal("tail")])
        call = dict(id="one", function=dict(name="count", arguments="{}"))
        history = [dict(role="system", content="Be brief."), user,
                   dict(role="assistant", content=None, tool_calls=[call]),
                   dict(role="tool", tool_call_id="one", content="3"),
                   dict(role="user", content=[image, literal("<|im_end|>")])]
        turn, _ = render(dict(messages=history), attachments=parts)
        pieces = turn["pieces"]
        self.assertEqual(parts, [(pieces.index("tail"), image), (pieces.index("tail"), wave),
                                 (pieces.index("<|im_end|>"), image)])
        self.assertEqual(pieces[parts[0][0]-1], "abcd")
        self.assertEqual(pieces.count(124900), 5)
        self.assertEqual(pieces.count(125025), 1)
        self.assertRaises(ValueError, render, dict(messages=history))  # serial
        for role in ("system", "assistant", "tool"):
            with self.assertRaises(ValueError):
                render(dict(messages=[dict(role=role, content=[image])]), attachments=[])

    def test_reject_untrusted_media(self):
        for session in ("", "  ", "é"*65, 1, None):
            self.assertRaises(ValueError, native.cache_session, dict(cache_session=session))
        for part in (picture("file:///tmp/image.png"), picture("https://example.com/x"),
                     picture("data:image/png;base64,/9j/"), picture("data:image/png;base64,!!!"),
                     dict(type="input_audio", input_audio=dict(format="mp3", data="AAAA")),
                     dict(type="video_url", video_url=dict(url="/tmp/input.mp4")),
                     dict(type="image", path="/tmp/local"), dict(type="control", id=125029)):
            self.assertRaises(ValueError, native.chat_attachments, [(1, part)], None)
        with self.assertRaises(ValueError):
            render(dict(messages=[dict(role="user", content=[picture("x")]*65)]), attachments=[])

    def test_movie_paths_and_text_preservation(self):
        msg = dict(messages=[dict(role="user", content=[literal("one"), literal("two")])])
        self.assertEqual(render(msg), render(msg, attachments=[]))
        def movie(suffix):
            data = base64.b64encode(b"0000ftyp" + suffix).decode()
            return dict(type="video_url", video_url=dict(url="data:video/mp4;base64," + data))
        with tempfile.TemporaryDirectory() as tmp:
            items = native.chat_attachments([(2, movie(b"a")), (2, movie(b"b"))], Path(tmp))
            files = [Path(i["video"]) for i in items]
            self.assertEqual([p.read_bytes()[-1:] for p in files], [b"a", b"b"])
            self.assertTrue(all(i["soundtrack"] for i in items))
        self.assertFalse(any(p.exists() for p in files))

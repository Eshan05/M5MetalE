"""Offline split checks with an isolated history and no checkpoint or model calls."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check


class Splits(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.history = self.folder / "seen.jsonl"
        self.history.write_text('{"family":"prior","keys":["original"],"split":"development"}\n')

    def claim(self, family, keys, split="holdout"):
        check.reserve(dict(family=family, keys=sorted(keys), split=split), self.history)

    def test_historical_content_stays_seen_across_families(self):
        known = set().union(*(json.loads(line)["keys"] for line in check.HISTORY.read_text().splitlines()))
        for path in (check.HERE / "regression").glob("*.json"):
            plan = json.loads(path.read_text())
            _, keys = check.prepare(plan, path.parent)
            self.assertFalse(keys - known, path.name)

    def test_family_and_content_are_independent(self):
        for family, keys in [("prior", ["different"]), ("renamed", ["fresh", "original"])]:
            with self.assertRaises(ValueError):
                self.claim(family, keys)
        self.claim("renamed", ["fresh"])  # Rejected suite never ran.
        self.claim("renamed", ["fresh"], "development")
        self.claim("renamed", ["fresh"], "regression")
        with self.assertRaises(ValueError):
            self.claim("again", ["fresh"])

    def test_copied_media_and_reformatted_text(self):
        for name in ("a.wav", "b.wav"):
            (self.folder / name).write_bytes(b"identical sample")
        self.claim("clip", check.request_keys(dict(wave=self.folder/"a.wav", prompt="A")))
        with self.assertRaises(ValueError):
            self.claim("copy", check.request_keys(dict(wave=self.folder/"b.wav", prompt="B", limit=7)))
        self.claim("note", check.request_keys(dict(document="The SUN", question="Which star?")))
        with self.assertRaises(ValueError):
            self.claim("copy", check.request_keys(dict(document="  the\nsun", question="New?", limit=2)))

    def test_two_simultaneous_claims(self):
        def compete(i):
            try:
                self.claim(f"run-{i}", ["same"])
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(compete, range(2))), 1)

    def test_crash_consumes_holdout_and_does_not_send_answers(self):
        plan = self.folder / "suite.json"
        request = dict(prompt="Test prompt")
        plan.write_text(json.dumps(dict(mode="media-batch", family="probe",
                                        cases=[dict(request=request, expected="secret key")])))
        cli = self.folder / "lfm3-check"
        cli.touch()
        shaders = self.folder / "MetalEngine_MetalEngine.bundle"
        shaders.mkdir()
        (shaders / "test.metal").touch()
        # Keep build provenance real for the runner and stand in for the external CLI.
        reserve = check.reserve
        argv = ["check.py", "holdout", str(plan), str(self.folder / "raw")]
        with (patch.object(check, "CLI", cli), patch.object(check, "ROOT", Path("/")),
              patch.object(check, "reserve", lambda entry: reserve(entry, self.history)),
              patch.object(check.context, "checkpoint_tokenizer_path"),
              patch.object(check.sys, "argv", argv),
              patch.object(check.subprocess, "run", side_effect=OSError("model failed")) as execute):
            with self.assertRaises(OSError):
                check.main()
            self.assertEqual(json.loads(execute.call_args.kwargs["input"]), [request])
            argv[-1] = str(self.folder / "retry")
            with self.assertRaisesRegex(ValueError, "Already exposed"):
                check.main()
            execute.assert_called_once()


if __name__ == "__main__":
    unittest.main()

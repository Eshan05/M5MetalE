"""Build a private service tree without using the real home or launchd."""
from pathlib import Path
import json
import plistlib
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
import serve
import setup_local


class FreshInstall(unittest.TestCase):
    def test_profile_and_service(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "agent").symlink_to(ROOT / "agent")
            release = root / ".build/release"
            (release / "MetalEngine_MetalEngine.bundle/Shaders").mkdir(parents=True)
            worker = release / "lfm3-check"
            worker.touch(mode=0o700)
            base = root / "Application Support/MetalEngine"
            setup_local.prepare(root, base)
            local = base / "OpenCode"
            key = serve.service_key(local / "key")
            job = plistlib.loads((local / (setup_local.LABEL + ".plist")).read_bytes())
            args = job["ProgramArguments"]
            self.assertTrue(Path(args[2]).is_file())
            self.assertEqual(args[args.index("--key-file") + 1], str(local / "key"))
            self.assertEqual(args[args.index("--idle-seconds") + 1], "600")
            profile = (base / "Codex/config.toml").read_text()
            self.assertIn(str(base / "Codex/models.json"), profile)
            self.assertIn(str(local / "key"), profile)
            provider = json.loads((local / "opencode.json").read_text())["providers"]["metalengine"]
            self.assertIn("lfm3-omni", provider["models"])
            self.assertEqual(provider["settings"]["apiKey"], "{file:" + str(local / "key") + "}")
            self.assertIn(provider["settings"]["baseURL"].removesuffix("/v1beta") + "/v1", profile)
            self.assertNotIn(key, profile + str(job) + str(provider))
            with self.assertRaises(FileExistsError):
                setup_local.prepare(root, base)
            self.assertEqual(key, serve.service_key(local / "key"))

"""Optional OpenCode 2.6.1 integration check using the local fixtures and a disposable home."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "evals/m5-air/repro/fixtures"
COLOR = "What color is the background at the end of this video? Answer with only the color."
SENTENCE = "the quick brown fox jumps over the lazy dog"
CASES = [
    (["fox396.wav"], "Transcribe the audio. Output only the transcript.", SENTENCE),
    (["red-blue.mp4"], COLOR, "blue"),
    (["blue-red.mp4"], COLOR, "red"),
    (["spoken-amount.wav", "invoice.png"], "Answer the spoken question about the invoice.", "324"),
    ([], "Read test.txt and give me only the project identifier.", "pepper-825"),
]


def verify(launcher, folder):
    home, work = folder / "home", folder / "work"
    home.mkdir()
    work.mkdir()
    (work / "test.txt").write_text("The project identifier is PEPPER-825.")
    config = dict(update="disable", share="disabled", snapshots=False, warming=False,
                  permissions=[dict(action="*", resource="*", effect="deny"),
                               dict(action="read", resource="test.txt", effect="allow")])
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "LANG", "USER", "SHELL") if k in os.environ}
    env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), XDG_CACHE_HOME=str(home / ".cache"),
               XDG_DATA_HOME=str(home / ".local/share"), XDG_STATE_HOME=str(home / ".local/state"),
               OPENCODE_CONFIG_CONTENT=json.dumps(config), DO_NOT_TRACK="1",
               OPENCODE_DISABLE_MODELS_FETCH="1", OPENCODE_DISABLE_AUTOUPDATE="1")
    failed = 0
    for files, prompt, expected in CASES:
        cmd = [sys.executable, "-B", str(launcher), "--generate-content", "--", "run",
               "--format", "json", "--title", "Local media check"]
        for name in files:
            shutil.copyfile(FIXTURES / name, work / name)
            cmd.extend(["-f", name])
        result = subprocess.run([*cmd, "--", prompt], env=env, cwd=work, capture_output=True, timeout=90)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        text = "".join(e["part"]["text"] for e in events if e["type"] == "text")
        reads = [e["part"] for e in events if e["type"] == "tool_use" and e["part"]["tool"] == "read"]
        passed = result.returncode == 0 and not any(e["type"] == "error" for e in events)
        passed &= expected in text.lower() and (bool(files) or any(r["state"]["status"] == "completed" for r in reads))
        print(json.dumps(dict(files=files or ["test.txt"], answer=text, passed=passed)), flush=True)
        failed += not passed
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, default=ROOT / "agent/serve.py")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="metale-opencode-") as folder:
        sys.exit(bool(verify(args.launcher.resolve(), Path(folder))))

"""Prepare a fresh shared Codex/OpenCode installation without activating it."""
import json
import os
from pathlib import Path
import plistlib
import secrets
import shutil
import sys
import tempfile

import codex_local
import serve

LABEL = "local.metalengine.opencode"
PORT = 18473


def prepare(root, base):
    if base.exists() or base.is_symlink():
        raise FileExistsError(f"Existing MetalEngine installation at {base}. No files changed.")
    release = root / ".build/release"
    bundle = "MetalEngine_MetalEngine.bundle"
    if not os.access(release / "lfm3-check", os.X_OK) or not (release / bundle / "Shaders").is_dir():
        raise ValueError("Expected a release worker and Metal shaders")
    service = base / "OpenCode"
    key = service / "key"
    url = f"http://127.0.0.1:{PORT}"
    provider = serve.provider(url, generate_content=True)
    provider.pop("env")
    provider["settings"]["apiKey"] = "{file:" + str(key) + "}"
    provider["models"][codex_local.SLUG] = provider["models"].pop("omni")
    job = dict(Label=LABEL, ProgramArguments=[
        sys.executable, "-EsB", str(service / "MetalEngine/agent/serve.py"), "--generate-content",
        "--service-port", str(PORT), "--key-file", str(key), "--idle-seconds", "600"],
        RunAtLoad=True, KeepAlive=True, ThrottleInterval=10, WorkingDirectory=str(service),
        StandardErrorPath=str(service / "errors.log"), Umask=0o077)

    # Build beside the destination. A failed copy cannot leave a half-installed profile.
    base.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base.parent) as tmp:
        stage = Path(tmp) / "MetalEngine"
        local = stage / "OpenCode"
        runtime = local / "MetalEngine"
        (runtime / "agent").mkdir(parents=True)
        (runtime / ".build/release").mkdir(parents=True)
        for module in ("serve", "batching", "protocol", "native", "generate", "responses"):
            shutil.copy2(root / "agent" / f"{module}.py", runtime / "agent")
        shutil.copy2(release / "lfm3-check", runtime / ".build/release")
        shutil.copytree(release / bundle, runtime / ".build/release" / bundle)
        with (local / "key").open("x") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(secrets.token_hex(32))
        (local / "opencode.json").write_text(json.dumps(dict(providers={"metalengine": provider}), indent=2) + "\n")
        (local / f"{LABEL}.plist").write_bytes(plistlib.dumps(job))
        codex_local.setup(stage / "Codex", url, key, profile=base / "Codex")
        stage.chmod(0o700)
        local.chmod(0o700)
        stage.rename(base)


def main():
    prepare(Path(__file__).resolve().parents[1], codex_local.BASE)
    service = codex_local.BASE / "OpenCode"
    print(f"Codex home: {codex_local.HOME}")
    print(f"OpenCode provider fragment: {service / 'opencode.json'}")
    print(f"Inactive LaunchAgent: {service / (LABEL + '.plist')}")
    print("Follow agent/README.md to enable the login service. No clients were reconfigured.")

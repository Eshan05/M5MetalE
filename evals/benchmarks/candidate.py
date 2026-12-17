"""Bind the isolated SwiftPM workspace to an already-built, trusted CLI archive."""
from pathlib import Path
import sys
import tarfile
from artifacts import digest, FIRST_ARCHIVE, FIRST_LAUNCHER
from hashlib import sha256

ARCHIVE = "MetalEngine-macos-arm64.tar.gz"
WORKER = ".build/release/lfm3-check"
STATIC = ("metal", "LICENSE", "agent/embeddings.py", "agent/serve.py", "agent/protocol.py", "agent/batching.py", "agent/native.py", "agent/generate.py", "agent/responses.py", "agent/codex_local.py", "agent/setup_local.py")


def inspect_package(archive, root):
    expected = Path(str(archive) + ".sha256").read_text().split()
    if archive.name != ARCHIVE or expected != [digest(archive), ARCHIVE]:
        raise ValueError("Candidate archive checksum mismatch")
    inputs = {name: root / name for name in STATIC}
    shaders = root / "Sources/MetalEngine/Shaders"
    for path in shaders.rglob("*"):
        if path.is_file():
            inputs[".build/release/MetalEngine_MetalEngine.bundle/Shaders/" +
                   path.relative_to(shaders).as_posix()] = path
    seen = set()
    with tarfile.open(archive, "r:gz") as tf:
        for entry in tf:
            if entry.isdir():
                if entry.name.split("/")[0] != "MetalEngine" or ".." in entry.name.split("/"):
                    raise ValueError("Unsafe package directory")
                continue
            name = entry.name.removeprefix("MetalEngine/")
            if (entry.name != "MetalEngine/" + name or not entry.isfile() or name in seen
                    or entry.size > 64 * 1024 * 1024 or name not in {*inputs, WORKER}):
                raise ValueError(f"Unexpected package entry {entry.name}")
            seen.add(name)
            data = tf.extractfile(entry).read()
            if name == WORKER:
                if not data or not entry.mode & 0o111:
                    raise ValueError("Invalid worker")
                worker = data
            elif name == "metal" and expected[0] == FIRST_ARCHIVE:
                if sha256(data).hexdigest() != FIRST_LAUNCHER:
                    raise ValueError("Wrong v0.1.0 launcher")
            elif data != inputs[name].read_bytes():
                raise ValueError(f"Candidate and checkout differ at {name}")
    if seen != {*inputs, WORKER}:
        raise ValueError("Incomplete candidate")
    return worker


if __name__ == "__main__":
    archive, dest = map(Path, sys.argv[1:])
    data = inspect_package(archive, Path.cwd())
    with dest.open("xb") as f:
        f.write(data)
    dest.chmod(0o755)

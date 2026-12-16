"""Identify the shipping CLI separately from Swift clients that require @testable."""
import hashlib
import json
from pathlib import Path

GGUF = "faee30fb688d077a32074f948b0ff24df3711d5225d14480522a7a87a73a7729"
PROJECTOR = "1800c20a0679321507db95b2d0d5e4a9f8451067b1db6c8ac392c39e60326948"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


FIRST_ARCHIVE = "66d6670e5ebb81bb1120ceec2a7dab3767bd33ac31cc2bfea20375c8b609ab0e"
FIRST_REVISION = "f3a8d34d7f091883493f14bd4e36ef4b3cadec2e"
FIRST_LAUNCHER = "e72b80fd1846a3f2203593ef04c54205ebcac7e9903a4ecf96c1d67e2a50c9ea"
FIRST_RUNTIME = "d59588b7229f3b1200f025999d280d5d7d29e45839940e9db0925df6ceb42d7b"


def runtime_digest(root, *, historical=False):
    """Fingerprint executable inputs independently of docs, evals and build outputs."""
    files = [root / "Package.swift", root / "metal", *(root / "agent").glob("*.py"),
             *(p for p in (root / "Sources").rglob("*") if p.is_file())]
    hashes = {str(p.relative_to(root)): digest(p) for p in files}
    if historical:
        hashes["metal"] = FIRST_LAUNCHER
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def harness_digest(root):
    """Fingerprint the measurement and scoring code independently of the runtime."""
    paths = [root / "scripts/benchmark.py", root / "scripts/check.sh", root / ".github/workflows/benchmarks.yml"]
    paths += [p for p in (root / "evals").rglob("*")
              if p.suffix in {".py", ".swift", ".sh", ".zsh"} and p.is_file()]
    hashes = {str(p.relative_to(root)): digest(p) for p in paths}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def inventory(directory, testing=False):
    resources = directory / "MetalEngine_MetalEngine.bundle"
    shaders = sorted(p for p in resources.rglob("*") if p.is_file())
    if not any(p.suffix == ".metal" for p in shaders):
        raise ValueError(f"Missing packaged shaders in {directory}")
    if testing:
        files = sorted((directory / "MetalEngine.build").glob("*.swift.o"))
        if not files:
            raise ValueError("Missing diagnostic objects")
    else:
        files = [directory / "lfm3-check", directory / "metal-engine"]
    return {str(p.relative_to(directory)): digest(p) for p in files + shaders}


def verify(directory, expected, testing=False):
    actual = inventory(directory, testing)
    if actual != expected:
        changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
        raise ValueError(f"Benchmark artifact changed in {directory}: {changed}")


if __name__ == "__main__":
    import sys
    with Path(sys.argv[2]).open("x") as f:
        json.dump(inventory(Path(sys.argv[1])), f, sort_keys=True)

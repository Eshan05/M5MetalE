"""Identify the shipping CLI separately from Swift clients that require @testable."""
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_digest(root):
    """Fingerprint executable inputs independently of docs, evals and build outputs."""
    files = [root / "Package.swift", root / "metal", *(root / "agent").glob("*.py"),
             *(p for p in (root / "Sources").rglob("*") if p.is_file())]
    hashes = {str(p.relative_to(root)): digest(p) for p in files}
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

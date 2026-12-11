"""Verify original driver files and restore historical source variants outside the checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = REPO / "Sources/MetalEngine"


def index(name):
    return json.loads((HERE / f"{name}.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    for name, spec in index("drivers").items():
        if sha(HERE / name) != spec["sha256"]:
            raise ValueError(f"Original driver changed: {name}")
    for label, specs in index("kernels").items():
        for spec in specs.values():
            if sha(REPO / spec["path"]) != spec["sha256"]:
                raise ValueError(f"Kernel mismatch in {label}: {spec['path']}")


def restore(label, out):
    """Use a new directory. Never mix old kernels into the release build."""
    verify()
    out.mkdir(mode=0o700)
    engine = out / "Sources/MetalEngine"
    engine.mkdir(parents=True)
    bundle = index("kernels").get(label, {})
    versions = index("versions").get(label)
    if versions:
        # Use the original module name and resources. SwiftPM also needs the
        # declared executable targets to exist even for a library-only build.
        shutil.copyfile(REPO / "Package.swift", out / "Package.swift")
        for name in ("lfm3-check", "metal-engine"):
            folder = out / "Sources" / name
            folder.mkdir()
            (folder / "main.swift").write_text("// Unused in historical library builds\n")
        for name in versions:
            if bundle and name.startswith("Shaders/"):
                continue
            (engine / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(BASE / name, engine / name)
        subprocess.run(["git", "apply", "--unidiff-zero", "--whitespace=nowarn",
                        HERE / f"{label}.patch"], cwd=engine, check=True)
    for name, spec in bundle.items():
        (engine / "Shaders").mkdir(exist_ok=True)
        shutil.copyfile(REPO / spec["path"], engine / "Shaders" / name)
    if versions:
        actual = {str(p.relative_to(engine)): sha(p) for p in engine.rglob("*") if p.is_file()}
        if actual != versions:
            raise ValueError(f"Incomplete or mismatched {label} sources")
        print(label, len(actual), "verified library sources")
    else:
        print(label, len(bundle), "verified shaders only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=sorted(set(index("versions")) | set(index("kernels"))))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    restore(args.label, args.out.resolve())

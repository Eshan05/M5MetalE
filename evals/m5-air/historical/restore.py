"""Verify original driver files and restore historical source variants outside the checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = REPO / "Sources/MetalEngine"


def index(name):
    return json.loads((HERE / f"{name}.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefill_sources():
    """Recover the shared inputs for the original shader and library snapshots."""
    paths = ("Scheduling/ContinuousBatch.swift", "Models/LFM3/Audio/AudioFeatures.swift",
             "Models/LFM3/Audio/AudioEncoder.swift", "Inference/DocumentAnswer.swift",
             "Shaders/audio_tensorops.metal", "Shaders/vision_ops.metal",
             "Shaders/lfm3_prepare.metal", "Shaders/lfm3_ops.metal", "Shaders/vision_attention.metal",
             "Shaders/lfm3_prefill.metal", "Models/LFM3/Text/LFM3GPU.swift")
    with TemporaryDirectory() as tmp:
        for rel in paths:
            dest = Path(tmp) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE / rel, dest)
        for patch in ("http-admission.patch", "live-decode.patch", "streaming-audio.patch", "batch-attention.patch", "prefill-swiglu.patch", "banded-prefill.patch", "prefix-cache.patch", "document-lookup.patch", "long-prefill.patch",
                      "prefill-schedule.patch", "prefill.patch"):
            subprocess.run(["git", "apply", "--unidiff-zero", HERE / patch], cwd=tmp, check=True)
        return {BASE / rel: (Path(tmp) / rel).read_bytes() for rel in paths}


def verify():
    originals = prefill_sources()
    for name, spec in index("drivers").items():
        if sha(HERE / name) != spec["sha256"]:
            raise ValueError(f"Original driver changed: {name}")
    for label, specs in index("kernels").items():
        for spec in specs.values():
            path = REPO / spec["path"]
            digest = hashlib.sha256(originals[path]).hexdigest() if path in originals else sha(path)
            if digest != spec["sha256"]:
                raise ValueError(f"Kernel mismatch in {label}: {spec['path']}")
    return originals


def restore(label, out):
    """Use a new directory. Never mix old kernels into the release build."""
    originals = verify()

    def copy_source(source, dest):
        if source in originals:
            dest.write_bytes(originals[source])
        else:
            shutil.copyfile(source, dest)

    out.mkdir(mode=0o700)
    engine = out / "Sources/MetalEngine"
    engine.mkdir(parents=True)
    bundle = index("kernels").get(label, {})
    versions = index("versions").get(label)
    if versions:
        # Use the original module name and resources. SwiftPM also needs the
        # declared executable targets to exist even for a library-only build.
        shutil.copyfile(REPO / "Package.swift", out / "Package.swift")
        for name in ("Runtime", "Benchmarks"):
            folder = out / "Sources" / name
            folder.mkdir()
            (folder / "main.swift").write_text("// Unused in historical library builds\n")
        for name in versions:
            if bundle and name.startswith("Shaders/"):
                continue
            (engine / name).parent.mkdir(exist_ok=True, parents=True)
            # Historical Swift targets were flat. Recreate that layout before
            # applying the original patches, then verify every output digest.
            source = BASE / name
            if name.endswith(".swift"):
                matches = list(BASE.rglob(name))
                if len(matches) != 1:
                    raise ValueError(f"Expected one source for {name}, found {matches}")
                source = matches[0]
            copy_source(source, engine / name)
        subprocess.run(["git", "apply", "--unidiff-zero", "--whitespace=nowarn",
                        HERE / "vision-order.patch", HERE / f"{label}.patch"], cwd=engine, check=True)
    for name, spec in bundle.items():
        (engine / "Shaders").mkdir(exist_ok=True)
        copy_source(REPO / spec["path"], engine / "Shaders" / name)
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

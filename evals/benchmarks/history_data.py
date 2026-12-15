"""Restore verified development measurements into an isolated benchmark workspace."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
INDEX = Path(__file__).with_name("history-data.json")
STORE = Path(os.environ.get("METALENGINE_HISTORY_DATA",
            Path.home() / "Dev/Data/MetalEngine/history-b942557.zip"))


def restore(dest, *, from_git=False, all_files=False):
    data = json.loads(INDEX.read_bytes())
    use_zip = not from_git and STORE.is_file()
    count = 0
    with ZipFile(STORE) if use_zip else nullcontext() as archive:
        for name, digest in data["sha256"].items():
            if not all_files and name in data["retired"]:
                continue
            target = dest / name
            if not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError(name)
            if archive:
                raw = archive.read(name)
            else:
                raw = subprocess.check_output(["git", "show", data["revision"] + ":" + name], cwd=ROOT)
            if sha256(raw).hexdigest() != digest:
                raise ValueError("Historical checksum mismatch for " + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(raw)
            count += 1
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--git", action="store_true", help="Use the original commit even if the local ZIP exists")
    p.add_argument("--all", action="store_true", help="Also recover retired reports and reference files")
    args = p.parse_args()
    args.destination.mkdir(parents=True)
    print("Verified and restored", restore(args.destination, from_git=args.git, all_files=args.all), "files")

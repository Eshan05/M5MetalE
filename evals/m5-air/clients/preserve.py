"""Keep only replay evidence, outside the disposable build and isolated OpenCode home."""
import argparse
import json
from pathlib import Path
import shutil
import wave

from measure import sha


def preserve(workspace, soak, out):
    # Never recurse into server logs, synthesized HOME, symlinks or build trees.
    files = ["build.json", "prepared.jsonl", "round10/compare.jsonl", "round10/media.jsonl",
             "round17/confirm.jsonl", "round23/check.jsonl", "http/http.jsonl", "agent/runs.jsonl",
             "metal-engine-eval-expansion/native.jsonl", "metal-engine-eval-expansion/ollama.jsonl"]
    files.extend(f"bench-{i}.json" for i in range(4))
    files.extend(f"round10/width{w}-{n}.jsonl" for w in (2,3) for n in (8,12))
    files.extend(f"{s}.log" for s in ("batch","media","http","speech","decode","cli",
                                      "concurrent","widths","agent","quality","long"))
    for i in (8, 9):
        name = f"round5/b{i}/results.jsonl"
        files.append(name)
        with (workspace / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                key = f"b{i}/{row['arm']}-{row['idx']:02d}.wav"
                if row["arm"] not in ("metal", "ollama") or key != row["filename"]:
                    raise ValueError("Unexpected recording")
                with wave.open(str(workspace / "round5" / key), "rb") as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                        wav.getnframes()) != (1, 2, 24000, row["pcm"]):
                        raise ValueError(key)
                files.append("round5/" + key)
    out.mkdir(mode=0o700)
    manifest = {}
    for base, names in [(workspace, files), (soak, ["soak.jsonl", "counters.jsonl"])]:
        for name in names:
            src = base / name
            dest = out / name
            if src.resolve() != src or not src.is_file() or dest.exists():
                raise ValueError(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            manifest[name] = sha(dest)
            if manifest[name] != sha(src):
                raise ValueError(name)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("soak", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    preserve(args.workspace.resolve(), args.soak.resolve(), args.destination.resolve())

"""Load only pinned inputs. Never execute code or extract paths from an archive."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(path.read_bytes())


def archive(path, name="runs.zip"):
    spec = read(HERE / "archives.json")[name]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Wrong SHA-256 for {name}")
    return ZipFile(path)


def cases(suite):
    return read(HERE / "cases" / (suite + ".json"))


def resolve(rows, path, out):
    """Check only selected fixtures, so synthetic cases can run without the archive."""
    specs = read(HERE / "fixtures.json")
    names = {r[k] for r in rows for k in ("image", "wave", "video") if r.get(k)}
    external = {name for name in names if specs[name]["archive"]}
    if external:
        if path is None:
            raise ValueError(f"Supply --archive runs.zip for {sorted(external)}")
        with archive(path) as z:
            for name in external:
                with (out / name).open("xb") as stream:
                    stream.write(z.read("fixtures/" + name))
    files = {}
    for name in names:
        src = (out if name in external else HERE / "fixtures") / name
        if hashlib.sha256(src.read_bytes()).hexdigest() != specs[name]["sha256"]:
            raise ValueError(f"Wrong fixture digest for {name}")
        files[name] = str(src)
    return [{**row, **{k: files[row[k]] for k in ("wave","video","image") if row.get(k)}}
            for row in rows]

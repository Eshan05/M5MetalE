"""Small fixed diagnostic panels. Only direct invocation accesses the network."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.request import urlopen
from urllib.error import HTTPError
import wave

IF_HASH = "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"
IF_COMMIT = "26d8ccdab6fec61b5c83ad6327ea8bda9e580288"
IF_TYPES = ("startend:quotation", "punctuation:no_comma", "detectable_format:json_format",
            "detectable_format:title", "startend:end_checker", "detectable_format:number_bullet_lists",
            "keywords:existence", "detectable_content:number_placeholders")
REVISIONS = {
    "echo840/OCRBench": "92a54bd1384387c178d5a07140a2d85e0a3d12e1",
    "m-a-p/OmniBench": "84dc3923e0f64b3c5926b32d2b08066cf67b3d15",
    "lighteval/RULER-4096-Qwen-3": "25bf040e8f405acec74f3ee0b14c54250f38b76d",
    "lighteval/RULER-16384-Qwen-3": "359c34183632cc18060de152e0cb819618e2cf6d",
    "lighteval/RULER-32768-Qwen-3": "4184f53bc9f8637e2d5a0c4e2a350199c4458dfe",
}
RULER = ("niah_multikey_1", "niah_multivalue", "vt")


def fetch(url, revision=None):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=35) as response:
                if revision and response.headers.get("x-revision") != revision:
                    raise ValueError("Dataset revision changed")
                data = response.read(16 << 20)
                if not data or len(data) == 16 << 20:
                    raise ValueError("Invalid asset size")
                return data
        except HTTPError as exc:
            if exc.code != 429 or attempt == 3:
                raise
            time.sleep(int(exc.headers.get("Retry-After", "65")))
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def row(dataset, split, index):
    url = (f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config=default"
           f"&split={split}&offset={index}&length=1")
    record, = json.loads(fetch(url, REVISIONS[dataset]))["rows"]
    if record["row_idx"] != index:
        raise ValueError("Unexpected example index")
    return record["row"]


def asset(item, dataset):
    url = item["src"]
    expected = f"https://datasets-server.huggingface.co/cached-assets/{dataset}/--/{REVISIONS[dataset]}/"
    if not url.startswith(expected):
        raise ValueError("Unexpected dataset media URL")
    return fetch(url)


def generate(dest, held=False):
    data = fetch(f"https://raw.githubusercontent.com/google-research/google-research/{IF_COMMIT}/instruction_following_eval/data/input_data.jsonl")
    if hashlib.sha256(data).hexdigest() != IF_HASH:
        raise ValueError("IFEval digest mismatch")
    rows = [json.loads(r) for r in data.splitlines()]
    eligible = [[x for x in rows if x["instruction_id_list"] == [kind]] for kind in IF_TYPES]
    if held:
        # Round robin so a rule with only two single-instruction rows cannot shrink the reserve.
        reserved = [x[i] for i in range(2,len(rows)) for x in eligible if len(x)>i][:8]
        groups = [reserved]
    else:
        groups = [group[:2] for group in eligible]
    for group in groups:
        for r in group:
            kind, = r["instruction_id_list"]
            yield dict(name=f"IFEval-{r['key']}", group="text", prompt=r["prompt"], limit=512,
                       rule=kind, target=r["kwargs"][0])
    for size in (4096, 16384, 32768):
        for split in RULER:
            r = row(f"lighteval/RULER-{size}-Qwen-3", split, int(held))
            name = f"RULER-{size}-{split}" + ("-1" if held else "")
            yield dict(name=name, group="long", prompt=r["input"],
                       limit=64, rule="retrieve", target=r["outputs"])
    for dataset, split, step in [("echo840/OCRBench", "test", 83), ("m-a-p/OmniBench", "train", 95)]:
        selected = 0
        for index in (range(1, 12 * step, step) if held else range(0, 12 * step, step)):
            if held and selected == 4:
                break
            # Row 1045 has a 30 s soundtrack. Keep speech intact at the CLI's 20 s limit.
            if split == "train" and index == 1045:
                continue
            name = f"{dataset.split('/')[1]}-{index}"
            r = row(dataset, split, index)
            image = dest / (name + ".jpg")
            if not image.exists():
                image.write_bytes(asset(r["image"], dataset))
            if split == "test":
                selected += 1
                yield dict(name=name, group="media", prompt=r["question"], limit=96,
                           image=image.name, rule="ocr", target=r["answer"])
                continue
            choices = r["options"]
            if len(choices) != 4 or choices.count(r["answer"]) != 1:
                raise ValueError(name)
            audio = dest / (name + ".mp3")
            if not audio.exists():
                audio.write_bytes(asset(next(a for a in r["audio"] if a["type"] == "audio/mpeg"), dataset))
            pcm = dest / (name + ".wav")
            if not pcm.exists():
                subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", audio, pcm], check=True)
            with wave.open(str(pcm)) as f:
                if held and f.getnframes() > 320000:
                    continue  # Predeclared CLI limit. Never truncate to get a score.
                if f.getparams()[:3] != (1, 2, 16000) or not 0 < f.getnframes() <= 320000:
                    raise ValueError(f"Unsupported clip {name}: {f.getnframes()/16000:.2f} s")
            selected += 1
            options = "\n".join(f"{k}. {v}" for k,v in zip("ABCD", choices))
            yield dict(name=name, group="media", prompt=r["question"]+"\n"+options+"\nAnswer with one letter only.",
                       image=image.name, wave=pcm.name, limit=16, rule="choice", target="ABCD"[choices.index(r["answer"])])


def score(task, reply):
    t = reply.strip()
    if not t:
        return False
    rule, target = task["rule"], task["target"]
    if rule == "choice":
        return t.upper().rstrip(".") == target
    if rule == "retrieve":
        return all(re.search(r"\b"+re.escape(v)+r"\b", t, re.I) for v in target)
    if rule == "ocr":
        norm = lambda s: " ".join(s.lower().split())
        return any(norm(a) and norm(a) in norm(t) for a in target)
    if rule == "startend:quotation":
        return len(t)>1 and t[0]==t[-1]=='"'
    if rule == "punctuation:no_comma":
        return "," not in t
    if rule == "detectable_format:json_format":
        try:
            json.loads(re.sub(r"^```(?:json|Json|JSON)?", "", t).removesuffix("```").strip())
            return True
        except ValueError:
            return False
    if rule == "detectable_format:title":
        return any(s.strip("<>").strip() for s in re.findall(r"<<[^\n]+>>", t))
    if rule == "startend:end_checker":
        return t.strip('"').lower().endswith(target["end_phrase"].strip().lower())
    if rule == "detectable_format:number_bullet_lists":
        return sum(len(re.findall(p,t,re.M)) for p in (r"^\s*\*[^*].*$", r"^\s*-.*$")) == target["num_bullets"]
    if rule == "keywords:existence":
        return all(re.search(k,t,re.I) for k in target["keywords"])
    if rule == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", t)) >= target["num_placeholders"]
    raise ValueError(rule)


PANEL_SHA256 = "75ca3cbf14e7b75296cfee21113405b435b8ecaebd6ce24583a0c6e6d4388571"


def disjoint(development, reserve):
    def values(panel, field):
        return {hashlib.sha256(Path(t[field]).read_bytes()).digest() if field != "prompt" else t[field]
                for group in panel.values() for t in group if t.get(field)}
    for field in ("prompt", "wave", "image"):
        # Image questions can legitimately share generic instructions.
        if field == "prompt":
            left, right = ({k:g for k,g in p.items() if k != "media"} for p in (development,reserve))
        else:
            left, right = development, reserve
        if values(left, field) & values(right, field):
            raise ValueError("Held-out panel overlaps development " + field)
    if {t["name"] for g in development.values() for t in g} & {t["name"] for g in reserve.values() for t in g}:
        raise ValueError("Held-out identities overlap")


def load(dest, held_digest=None):
    groups = {}
    ledger = dest / "cases.json"
    if held_digest is not None and not re.fullmatch(r"[0-9a-f]{64}", held_digest):
        raise ValueError("Set METALENGINE_HOLDOUT_SHA256 to the reviewed --holdout manifest digest")
    if not ledger.is_file():
        raise FileNotFoundError(f"Prepare the external panel first: python3 -B evals/benchmarks/public_cases.py {dest}")
    raw = ledger.read_bytes()
    if hashlib.sha256(raw).hexdigest() != (PANEL_SHA256 if held_digest is None else held_digest):
        raise ValueError("Unexpected public case manifest. Check revision, conversion and scoring inputs.")
    manifest = json.loads(raw)
    if manifest["revisions"] != REVISIONS or manifest["ifeval"] != IF_HASH:
        raise ValueError("Panel versions differ")
    for t in manifest["cases"]:
        for key in ("image","wave"):
            if key in t:
                path = dest/t[key]
                if path.parent != dest or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != t.pop(key+"SHA256"):
                    raise ValueError(t["name"])
                t[key] = str(path)
        groups.setdefault(t.pop("group"), []).append(t)
    sizes = {"text":16, "long":9, "media":23} if held_digest is None else {"text":8, "long":9, "media":8}
    if held_digest is not None:
        media = [t["rule"] for t in groups["media"]]
        if (media.count("ocr") != 4 or media.count("choice") != 4
                or not all(t["rule"] in IF_TYPES for t in groups["text"])
                or {t["name"] for t in groups["long"]} !=
                   {f"RULER-{n}-{s}-1" for s in RULER for n in (4096,16384,32768)}):
            raise ValueError("Holdout selection")
    if {k:len(v) for k,v in groups.items()} != sizes:
        raise ValueError("Panel coverage")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--holdout", action="store_true", help="Prepare in a separate empty directory")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    ledger = args.dest / "cases.json"
    if args.holdout and any(args.dest.iterdir()):
        parser.error("Use a new empty holdout directory")
    if not ledger.exists():
        records = []
        for t in generate(args.dest, args.holdout):
            print(t["name"], flush=True)
            for key in ("wave","image"):
                if key in t:
                    t[key+"SHA256"] = hashlib.sha256((args.dest/t[key]).read_bytes()).hexdigest()
            records.append(t)
        ledger.write_text(json.dumps(dict(cases=records, revisions=REVISIONS, ifeval=IF_HASH)))
    pin = hashlib.sha256(ledger.read_bytes()).hexdigest() if args.holdout else None
    print("Prepared",sum(map(len,load(args.dest, pin).values())),"examples")
    if pin:
        print("METALENGINE_HOLDOUT_SHA256="+pin)

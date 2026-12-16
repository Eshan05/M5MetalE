"""Promote only an offline-verified release. No engine imports or network access."""
import argparse
import json
from pathlib import Path
import re
import runpy
from statistics import median

from artifacts import digest
from bench_protocol import VERSION, PRIMARY, LLAMA, Q8, fingerprint
from context_curve import EXCERPTS
from publication import verify, write

ROOT = Path(__file__).resolve().parents[2]
ARCHIVED = "![LFM3 Omni decode speed across eight context lengths on the M5 Air for MetalEngine, MLX-VLM, Ollama and llama.cpp](evals/m5-air/overview.svg)"


def replace(text, key, content):
    begin, end = f"<!-- {key} -->\n", f"<!-- /{key} -->"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError("Missing or duplicated generated README region " + key)
    left, tail = text.split(begin)
    _, right = tail.split(end)
    return left + begin + (content+"\n" if content else "") + end + right


def historical(text):
    return replace(replace(text, "verified-results", ""), "decode-figure", ARCHIVED)


def archive_id(text):
    # Freeze older presentation blocks, including prose which has no v4 trial set.
    return fingerprint([text.split("## Quick start")[0],
                        text.split("## Concurrent requests and repeat media")[1].split("## Inside the engine")[0]])


def extract(snapshot, tag):
    if (not re.fullmatch(r"v\d+\.\d+\.\d+", tag) or snapshot["status"] != "passed"
            or snapshot["tier"] != "release" or snapshot["schema"] != VERSION):
        raise ValueError("Expected a verified tagged release")
    data = dict(tag=tag, worker=snapshot["run"]["worker"], package=snapshot["run"]["packageSHA256"],
                source=snapshot["run"]["commit"], protocol=VERSION, snapshot=fingerprint(snapshot))
    metrics = snapshot["metrics"]
    engines = (*PRIMARY, LLAMA, Q8)
    data["curve"] = {e:{str(n):metrics[f"review-{n}/{e}/decodeTPS"]["median"] for n in EXCERPTS}
                     for e in (*PRIMARY,LLAMA)}
    data["review"] = {e:{k:metrics[f"review-32585/{e}/{k}"] for k in
                        ("firstMS","decodeTPS","wallMS","footprintMB","rssMB","mjPerToken")} for e in engines}
    data["media"] = {name:{e:dict(wall=metrics[f"{name}/{e}/wallMS"]["median"],
                                 **snapshot["checks"][f"{name}/{e}"]) for e in PRIMARY}
                     for name in ("shapes1024","mixed-amount","asr-negation")}
    data["quality"] = {p:{e:sum(ok for k,ok in snapshot["controls"].items() if k.startswith(f"{p}.{e}."))
                          for e in PRIMARY} for p in ("held","public")}
    data["http"] = metrics["http/continuous/four/burstTPS"]["median"]
    data["sustained"] = metrics["endurance/deliveredTPS"]["median"]
    data["speech"] = median(metrics[f"speech/native/{i}/firstMS"]["median"] for i in range(1,13))
    data["live"] = metrics["diagnostic/live.finishMS"]["median"]
    return data


def render(text, data):
    series = {e:{n:data["curve"][e][str(n)] for n in EXCERPTS} for e in (*PRIMARY,LLAMA)}
    chart = runpy.run_path(str(ROOT/"evals/m5-air/charts.py"))["overview"](series)
    tag = data["tag"]
    link = "https://github.com/Eshan05/M5MetalE/releases/download/"+tag+"/summary.md"
    table = [f"### {tag} · 32K code prompt", "",
             f"Median client timings for 128 generated tokens after 32,585 input tokens. "
             f"Memory shows maximum worker footprint and sampled RSS. [Trials and uncertainty]({link})", "",
             "| Configuration | n | First text | Decode | Total | Footprint / RSS | Energy per token |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for engine in (*PRIMARY,LLAMA,Q8):
        m = data["review"][engine]
        table.append(f"| {engine} | {m['wallMS']['n']} | {m['firstMS']['median']/1000:.2f} s | "
                     f"{m['decodeTPS']['median']:.1f} tok/s | {m['wallMS']['median']/1000:.2f} s | "
                     f"{m['footprintMB']['maximum']/1000:.2f} / {m['rssMB']['maximum']/1000:.2f} GB | "
                     f"{m['mjPerToken']['median']:.1f} mJ |")
    table += ["", "The fixed-length task measures speed. Each graded row below shows median time across "
              "all attempts and the number correct.", "", "| Workload | MetalEngine | Ollama | MLX-VLM |",
              "|---|---:|---:|---:|"]
    for key, name in [("shapes1024","Image"), ("mixed-amount","Image and speech"), ("asr-negation","Transcription")]:
        row = data["media"][key]
        table.append(f"| {name} | " + " | ".join(f"{row[e]['wall']:.0f} ms · {row[e]['passed']}/{row[e]['total']}"
                                                 for e in PRIMARY)+" |")
    for key, label, total in (("held","Reserved subset",25),("public","Development subset",48)):
        table.append(f"| {label} | "+" | ".join(f"{data['quality'][key][e]}/{total}" for e in PRIMARY)+" |")
    table += ["", f"Four HTTP clients delivered **{data['http']:.1f} tok/s** in aggregate. "
              f"Median live finalization took **{data['live']:.0f} ms**. Separate library diagnostics recorded "
              f"**{data['sustained']:.1f} tok/s** across three cached 15-minute sessions and "
              f"**{data['speech']:.1f} ms** to first audio across prompt medians.", "",
              "### Historical comparisons"]
    text = replace(text, "decode-figure", f"![{tag} median decode rate by context length](evals/published/overview.svg)"
                   f"\n\n**{tag} · Median decode speed on the M5 Air**")
    return replace(text,"verified-results","\n".join(table)), chart


def check_page(root, text):
    dest = root/"evals/published"
    meta = json.loads((dest/"manifest.json").read_bytes())
    base = historical(text)
    if archive_id(base) != meta["archive"]:
        raise ValueError("Archived README figures changed")
    if meta["release"] is None:
        if text != base or any((dest/name).exists() for name in ("results.json","overview.svg")):
            raise ValueError("Unexpected release figures")
    else:
        data = json.loads((dest/"results.json").read_bytes())
        if fingerprint(data) != meta["release"] or data["snapshot"] != meta["snapshot"]:
            raise ValueError("Published extract differs from manifest")
        expected, chart = render(base, data)
        if text != expected or (dest/"overview.svg").read_text() != chart:
            raise ValueError("Stale release figures")
    return base


def promote(root, out, package, commit, tag, *, check=False):
    prior = out/"baseline.json"
    snapshot = json.loads((out/"snapshot.json").read_bytes())
    verify(out, package, commit, json.loads(prior.read_bytes()) if prior.exists() else None, snapshot)
    import subprocess
    if (subprocess.check_output(["git","rev-parse","HEAD"], cwd=root,text=True).strip() != commit
            or not re.fullmatch(r"v\d+\.\d+\.\d+",tag)
            or (not check and subprocess.check_output(["git","rev-parse",f"refs/tags/{tag}^{{commit}}"],
                                                       cwd=root,text=True).strip() != commit)):
        raise ValueError("Check out the exact tagged revision for promotion")
    if snapshot["run"].get("historicalRuntime"):
        raise ValueError("The reference is for regression comparison only")
    data = extract(snapshot, tag)
    readme = root/"README.md"
    dest = root/"evals/published"
    base = check_page(root, readme.read_text())
    page, chart = render(base, data)
    if check:
        return
    write(dest/"results.json", data)
    write(dest/"manifest.json", dict(archive=archive_id(base), release=fingerprint(data),
                                     snapshot=data["snapshot"], evidenceSHA256=digest(out/"snapshot.json")))
    (dest/"overview.svg").write_text(chart)
    readme.write_text(page)
    check_page(root, page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("commit")
    parser.add_argument("tag")
    parser.add_argument("--check", action="store_true", help="Verify evidence and render in memory only")
    args = parser.parse_args()
    promote(ROOT, args.evidence, args.package, args.commit, args.tag, check=args.check)

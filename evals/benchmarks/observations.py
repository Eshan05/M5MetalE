"""Publish measured numbers and case IDs without prompts, answers or media."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from context_curve import ENGINES, EXCERPTS
from artifacts import digest, runtime_digest

AIR = Path(__file__).resolve().parents[1] / "m5-air"
GROUPS = {
    "text": ("text-code", "text-explain", "review-2049"),
    "image": ("shapes1024", "screen-highlight", "ocr768", "earth-nasa"),
    "mixed": ("mixed-amount", "spoken-jpeg"),
}
FIELDS = "engine name input count correct firstTextMS decodeTPS wall p95MB processPeakMB cpuMJ gpuMJ dramMJ".split()


def read_observations(folder, stem, engines):
    manifest = json.loads((folder / (stem + ".json")).read_bytes())
    data = folder / (stem + ".csv")
    if digest(data) != manifest["csvSHA256"]:
        raise ValueError("Observation data changed")
    table = {e: {} for e in engines}
    with data.open() as f:
        for row in csv.DictReader(f):
            cases = table[row["engine"]]
            name = row["name"]
            if name in cases or row["correct"] not in ("", "True", "False"):
                raise ValueError(name)
            for k in FIELDS[5:]:
                if row[k] == "" and k in ("decodeTPS", "firstTextMS"):
                    continue
                row[k] = float(row[k])
                if not math.isfinite(row[k]) or row[k] < 0:
                    raise ValueError(k)
            if name.startswith("review-"):
                if (int(row["input"]) != int(name[7:]) or int(row["count"]) != 128
                        or not row["decodeTPS"] > 0):
                    raise ValueError(name)
            cases[name] = row
    return table, manifest


def load_q8(folder=AIR):
    rows, meta = read_observations(folder, "mlx-q8", ("MetalEngine", "MLX-VLM", "MLX-Q8"))
    base = json.loads((folder / "observations.json").read_bytes())
    if any(meta[k] != base[k] for k in ("worker", "model", "mlxModel", "packageSHA256")):
        raise ValueError("Q8 comparison uses a different build or model")
    expected = {"text-control", *(f"review-{n}" for n in EXCERPTS)}
    expected.update(*GROUPS.values())
    if any(set(cases) != expected for cases in rows.values()):
        raise ValueError("Incomplete Q8 comparison")
    for name in expected:
        if len({cases[name]["input"] for cases in rows.values()}) != 1:
            raise ValueError(f"Q8 prompt lengths differ for {name}")
    return rows


def load(folder=AIR):
    table, _ = read_observations(folder, "observations", ENGINES)
    common = set(table["Ollama"])
    if len(common) != 90:
        raise ValueError("Missing shared cases")
    for engine, cases in table.items():
        expected = common if engine == "Ollama" else common | {f"video-{i}" for i in range(4)}
        if set(cases) != expected or not all(f"review-{n}" in cases for n in EXCERPTS):
            raise ValueError(engine)
    return table


def export(root, folder):
    folder.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((root / "full/revision.json").read_bytes())
    worker = manifest["artifacts"]["release"]["lfm3-check"]
    hashes = {k: manifest[k] for k in ("model", "mlxModel", "source", "commit", "dirty", "packageSHA256",
                                     "swift", "macOS", "mlx", "ollama", "chip")}
    hashes["worker"] = worker
    hashes["shaders"] = {k: v for k, v in manifest["artifacts"]["release"].items()
                         if k.startswith("MetalEngine_MetalEngine.bundle/")}
    if not hashes["shaders"]:
        raise ValueError("Missing shader manifest")
    if "runtimeSHA256" in manifest:
        hashes["runtimeSHA256"] = manifest["runtimeSHA256"]
    else:
        # The first published run archived its inputs before inline hashing existed.
        import tempfile
        import zipfile
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            with zipfile.ZipFile(root / "recipes/benchmark-inputs.zip") as archive:
                archive.extractall(tmp)
            hashes["runtimeSHA256"] = runtime_digest(Path(tmp))
    rows = []
    for job, count in (("once", 134), ("public", 144)):
        meta = json.loads((root / job / "once.json").read_bytes())
        provenance = meta["run"]
        raw = root / job / "requests.jsonl"
        if (provenance["worker"] != worker or provenance["package"] != hashes["packageSHA256"]
                or provenance["model"] != hashes["model"] or digest(raw) != meta["rowsSHA256"]
                or meta["requests"] != count):
            raise ValueError("Mixed or incomplete run")
        batch = [json.loads(r) for r in raw.read_bytes().splitlines()]
        if len(batch) != count:
            raise ValueError(job)
        hashes[job] = dict(requests=count, workload=provenance["workload"], rowsSHA256=digest(raw))
        rows.extend(batch)
    path = folder / "observations.csv"
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    hashes["csvSHA256"] = digest(path)
    (folder / "observations.json").write_text(json.dumps(hashes, indent=2)+"\n")
    load(folder)


def advantage_table(rows, q8):
    lines = ["| MetalEngine advantage | Ollama | MLX-VLM BF16 | MLX-VLM NVFP4 + Q8 |",
             "|---|---:|---:|---:|"]

    def measure(name, value, unit, digits=2):
        def advantage(run, engine):
            metal, other = value(run["MetalEngine"]), value(run[engine])
            if unit in ("GB", "mJ"):
                return f"{1 - metal / other:.0%} less"
            speedup = metal / other if unit == "tok/s" else other / metal
            return f"{speedup:.2f}×"

        # Both MLX columns share the MetalEngine control from the precision comparison.
        values = [advantage(rows, "Ollama"), advantage(q8, "MLX-VLM"), advantage(q8, "MLX-Q8")]
        lines.append("| " + name + " | " + " | ".join(values) + " |")

    workloads(measure)
    return "\n".join(lines)


def table(rows):
    lines = ["| Workload | MetalEngine | Ollama | MLX-VLM BF16 |", "|---|---:|---:|---:|"]

    def measure(name, value, unit, digits=2):
        metal, ollama, mlx = (value(rows[e]) for e in ENGINES)
        lines.append(f"| {name} | **{metal:.{digits}f} {unit}** | {ollama:.{digits}f} {unit} | "
                     f"{mlx:.{digits}f} {unit} |")

    workloads(measure, links=False)
    return "\n".join(lines)


def q8_table(rows):
    lines = ["| Workload | MetalEngine | MLX-VLM BF16 | MLX-VLM NVFP4 + Q8 |", "|---|---:|---:|---:|"]

    def measure(name, value, unit, digits=2):
        values = [f"{value(rows[e]):.{digits}f} {unit}" for e in ("MetalEngine", "MLX-VLM", "MLX-Q8")]
        lines.append("| " + name + " | " + " | ".join(values) + " |")

    workloads(measure, links=False)
    return "\n".join(lines)


def workloads(measure, links=True):
    measure("Decode at 256 tokens", lambda r: r["review-256"]["decodeTPS"], "tok/s", 1)
    measure("Decode at 32K", lambda r: r["review-32585"]["decodeTPS"], "tok/s", 1)
    measure("2K review · full reply", lambda r: r["review-2049"]["wall"], "s")
    measure("32K review · first text", lambda r: r["review-32585"]["firstTextMS"]/1000, "s")
    review = "[32K review](docs/PERFORMANCE.md#decode-speed-by-context-length)" if links else "32K review"
    measure(f"{review} · full reply",
            lambda r: r["review-32585"]["wall"], "s")
    for name, key in (("Image question", "image"), ("Spoken question + image", "mixed")):
        measure(f"[{name}](#images-audio-and-memory)" if links else name, lambda r: mean(r[n]["wall"] for n in GROUPS[key]), "s")
    measure("32K review · peak memory", lambda r: r["review-32585"]["processPeakMB"]/1000, "GB")
    measure("Media · peak memory",
            lambda r: max(r[n]["processPeakMB"] for n in GROUPS["image"]+GROUPS["mixed"])/1000, "GB")
    measure("Text energy per token", lambda r: sum(sum(r[n][k+"MJ"] for k in ("cpu","gpu","dram"))
            for n in GROUPS["text"])/sum(int(r[n]["count"]) for n in GROUPS["text"]), "mJ", 1)


def panel(rows):
    lines = ["| Diagnostic subset | MetalEngine | Ollama | MLX-VLM |", "|---|---:|---:|---:|"]
    for task, n in (("IFEval",16), ("RULER",9), ("OCRBench",12), ("OmniBench",11)):
        counts = []
        for engine in ENGINES:
            answers = [r["correct"] for name,r in rows[engine].items() if name.startswith(task + "-")]
            if len(answers) != n or "" in answers:
                raise ValueError(task)
            counts.append(f"{answers.count('True')}/{n}")
        lines.append("| " + task + " | " + " | ".join(counts) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.results, args.destination)
    rows = load(args.destination)
    print(table(rows), panel(rows), sep="\n\n")

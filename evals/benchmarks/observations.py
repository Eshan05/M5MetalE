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


def load_llama(folder=AIR):
    rows, meta = read_observations(folder, "llama-cpp", ("MetalEngine", "llama.cpp"))
    plan = json.loads((folder / "mlx-q8.json").read_bytes())
    if (meta["model"] != plan["model"] or meta["workload"] != plan["workload"]
            or meta["runtimeSHA256"] != json.loads((folder / "observations.json").read_bytes())["runtimeSHA256"]):
        raise ValueError("llama.cpp comparison used a different model, workload or runtime")
    validate_precision_panel(rows)
    for name in GROUPS["text"]:
        if any(int(cases[name]["count"]) != 128 for cases in rows.values()):
            raise ValueError("Incomplete text energy measurement")
    return rows


def llama_memory(folder=AIR):
    stem = folder / "llama-cpp-memory"
    meta = json.loads(stem.with_suffix(".json").read_bytes())
    base = json.loads((folder / "llama-cpp.json").read_bytes())
    if (any(meta[k] != base[k] for k in ("server", "worker", "model", "gguf", "projector", "workload"))
            or digest(stem.with_suffix(".csv")) != meta["csvSHA256"]):
        raise ValueError("Unexpected memory measurement or build")
    rows = {}
    with stem.with_suffix(".csv").open() as stream:
        for row in csv.DictReader(stream):
            key = row["engine"], row["name"]
            pair = float(row["processPeakMB"]), float(row["sampledRSSMB"])
            if key in rows or not all(0 < v < math.inf for v in pair):
                raise ValueError(key)
            rows[key] = pair
    peaks = {}
    for label, names in (("32K review", ("review-32585",)), ("Media", GROUPS["image"] + GROUPS["mixed"])):
        peaks[label] = {}
        for engine in ("MetalEngine", "llama.cpp"):
            samples = [rows.pop((engine, n)) for n in names]
            peaks[label][engine] = tuple(max(values)/1000 for values in zip(*samples))
    if rows:
        raise ValueError("Unexpected resident-memory cases")
    return peaks


def load_q8(folder=AIR):
    rows, meta = read_observations(folder, "mlx-q8", ("MetalEngine", "MLX-VLM", "MLX-Q8"))
    base = json.loads((folder / "observations.json").read_bytes())
    if any(meta[k] != base[k] for k in ("worker", "model", "mlxModel", "packageSHA256")):
        raise ValueError("Q8 comparison uses a different build or model")
    validate_precision_panel(rows)
    return rows


def validate_precision_panel(rows):
    expected = {"text-control", *(f"review-{n}" for n in EXCERPTS)}
    expected.update(*GROUPS.values())
    if any(set(cases) != expected for cases in rows.values()):
        raise ValueError("Incomplete precision comparison")
    for name in expected:
        if len({cases[name]["input"] for cases in rows.values()}) != 1:
            raise ValueError(f"Prompt lengths differ for {name}")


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


def advantage_table(rows, q8, llama):
    lines = ["| MetalEngine vs. | Ollama | MLX-VLM BF16 | MLX-VLM NVFP4 + Q8 | [llama.cpp](docs/PERFORMANCE.md#llamacpp) |",
             "|---|---:|---:|---:|---:|"]

    def measure(name, value, unit, digits=2):
        if unit == "GB":
            name = name.replace("peak memory", "[peak footprint](docs/PERFORMANCE.md#memory-accounting)")

        def advantage(run, engine):
            metal, other = value(run["MetalEngine"]), value(run[engine])
            if unit in ("GB", "mJ"):
                change = metal / other - 1
                return f"{abs(change):.0%} " + ("less" if change < 0 else "more")
            speedup = metal / other if unit == "tok/s" else other / metal
            return f"{speedup:.2f}×"

        # Both MLX columns share the MetalEngine control from the precision comparison.
        values = [advantage(rows, "Ollama"), advantage(q8, "MLX-VLM"), advantage(q8, "MLX-Q8"),
                  advantage(llama, "llama.cpp")]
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
    return paired_table(rows, {"MetalEngine": "MetalEngine", "MLX-VLM": "MLX-VLM BF16", "MLX-Q8": "MLX-VLM NVFP4 + Q8"})


def paired_table(rows, engines, memory=None):
    lines = ["| Workload | " + " | ".join(engines.values()) + " |", "|---|" + "---:|" * len(engines)]

    def measure(name, value, unit, digits=2):
        if unit == "GB" and memory is not None:
            label = name.removesuffix(" · peak memory")
            name = f"{label} · peak footprint / RSS"
            values = [f"{footprint:.2f} GB / {rss:.2f} GB" for footprint, rss in
                      (memory[label][e] for e in engines)]
        else:
            values = [f"{value(rows[e]):.{digits}f} {unit}" for e in engines]
        lines.append("| " + name + " | " + " | ".join(values) + " |")

    workloads(measure, links=False)
    return "\n".join(lines)


def workloads(measure, links=True):
    measure("Decode at 256 tokens", lambda r: r["review-256"]["decodeTPS"], "tok/s", 1)
    measure("Decode at 32K", lambda r: r["review-32585"]["decodeTPS"], "tok/s", 1)
    measure("2K review · 128 tokens", lambda r: r["review-2049"]["wall"], "s")
    measure("32K review · first text", lambda r: r["review-32585"]["firstTextMS"]/1000, "s")
    review = "[32K review](docs/PERFORMANCE.md#decode-speed-by-context-length)" if links else "32K review"
    measure(f"{review} · 128 tokens",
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

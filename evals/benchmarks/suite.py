"""Driver for scripts/benchmark.py. All mutable paths are private to this run."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import artifacts
import compare as bench
from context_curve import EXCERPTS

TIER, DEST, *previous = sys.argv[1:]
MODE = {"regression": "smoke", "release": "full"}.get(TIER, TIER)
OUT = Path(DEST)
if TIER in ("release", "regression", "smoke"):
    OUT = OUT / "diagnostics"
PY = [sys.executable, "-B"]
AIR = Path("evals/m5-air")
CLIENTS = AIR / "clients"
M = Path("evals/multimodal")
SUITES = "batch media http speech decode cli concurrent widths agent quality long".split()
PREFIX = {
    "prefix-short": [], "prefix-bf16": ["--head", "bf16", "--rounds", "2"],
    "prefix-cow": ["--rows", "4200", "--rounds", "2"],
    "prefix-miss": ["--rows", "4200", "--rounds", "1", "--long-interruption", "miss"],
    "prefix-hit": ["--rows", "4200", "--rounds", "1", "--long-interruption", "hit", "--budget-mib", "256"],
}
REVIEW = AIR / "mlx-vlm-32k"
FULL = MODE == "full"
TEMP = Path.cwd().parent
stages = []
release = Path(".build/release")
testing = TEMP / "diagnostics/release"
pinned = {}


def guard(label):
    if not pinned:
        return
    artifacts.verify(release, pinned["release"])
    if "diagnostics" in pinned:
        artifacts.verify(testing, pinned["diagnostics"], testing=True)
    power = output("pmset", "-g", "batt").splitlines()
    with (OUT / "power.log").open("a") as log:
        print(label, *power, file=log)


def pin_build(info):
    manifest = OUT / "release-hashes.json"
    if MODE == "plan":
        stage("release-build", "swift", "build", "-c", "release", "-j", "3")
        pinned["release"] = artifacts.inventory(release)
    else:
        os.environ["METAL_RELEASE_MANIFEST"] = str(manifest)
        stage("package", "./scripts/check.sh", "--m5")
        del os.environ["METAL_RELEASE_MANIFEST"]
        pinned["release"] = json.loads(manifest.read_bytes())
        bundle = Path(".build/dist/MetalEngine-macos-arm64.tar.gz")
        shutil.copyfile(bundle, OUT / bundle.name)
        shutil.copyfile(str(bundle) + ".sha256", OUT / (bundle.name + ".sha256"))
        info["packageSHA256"] = artifacts.digest(OUT / bundle.name)
        if info.get("candidateSHA256", info["packageSHA256"]) != info["packageSHA256"]:
            raise ValueError("Candidate archive changed during staging")
        shutil.copyfile(".build/http-queue.jsonl", OUT / "http-queue.jsonl")
        shutil.copyfile(".build/video-accuracy.json", OUT / "video-accuracy.json")
    guard("release")
    if MODE != "smoke" or TIER == "regression":
        stage("diagnostic-library", "swift", "build", "-c", "release", "-j", "3",
              "--target", "MetalEngine", "--scratch-path", testing.parent, "-Xswiftc", "-enable-testing")
        os.environ["METAL_TEST_LIB"] = str(testing)
        pinned["diagnostics"] = artifacts.inventory(testing, testing=True)
        for name, sha in pinned["diagnostics"].items():
            if name.startswith("MetalEngine_MetalEngine.bundle/") and sha != pinned["release"].get(name):
                raise ValueError(f"Diagnostic resource differs: {name}")
    info["artifacts"] = pinned
    (OUT / "revision.json").write_text(json.dumps(info, indent=2))


def stage(name, *args, data=None, stdin=None, allowed=(0,)):
    guard("before " + name)
    print(name, flush=True)
    path = OUT / (name + ".log")
    with path.open("xb") as log:
        result = subprocess.run(args, stdin=stdin, stdout=log if not data else data, stderr=log)
    if result.returncode not in allowed:
        raise RuntimeError(f"{name} failed, see {path}")
    guard("after " + name)
    stages.append(name)
    (OUT / "completed.json").write_text(json.dumps(stages))
    return result.returncode


def output(*cmd):
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()


def prepare():
    for cmd in ("opencode", "say", "swiftc"):
        if not shutil.which(cmd):
            raise RuntimeError(f"Missing {cmd}")
    voices = {line.split()[0] for line in output("say", "-v", "?").splitlines() if line.strip()}
    if not {"Samantha", "Aman"} <= voices:
        raise RuntimeError("The name checks require the Aman and Samantha voices")
    Path(".venv-ref").symlink_to(bench.MLX / ".venv", target_is_directory=True)
    stage("charts", *PY, AIR / "charts.py", "--check")
    stage("published", *PY, "evals/benchmarks/published.py")
    stage("build-clients", *PY, CLIENTS / "measure.py", TEMP / "current", "prepare", "--archive", bench.ARCHIVE)
    # Validate every invocation and exact input before starting the long runs.
    for cmd in (["zsh", "-n", AIR / "endurance.zsh"], ["zsh", "-n", M / "run.zsh"]):
        subprocess.run(cmd, check=True)
    from inputs import cases
    for suite in ("burst", "mixed", "width2", "width3", "prompts", "design", "video"):
        if not cases(suite):
            raise ValueError(f"Empty {suite}")
    stage("document-plan", bench.PYTHON, "-B", "evals/long-context/controls.py", TEMP / "documents.json")
    documents = TEMP / "archive-documents"
    documents.mkdir()
    stage("document-fixtures", bench.PYTHON, "-B", "evals/long-context/document_cases.py", documents)
    if len(json.loads((documents / "answers.json").read_bytes())) != 22:
        raise ValueError("Incomplete archived document suite")
    stage("kernels", "bash", "evals/benchmarks/probes.sh", MODE, TEMP)


def measure_release():
    current, soak = TEMP / "current", TEMP / "soak"
    if TIER == "release":
        from measurement import Conditions
        conditions = Conditions(strict=True)
        conditions.settle()
    stage("endurance", "zsh", AIR / "endurance.zsh", soak, "--four-rows")
    if TIER == "release":
        conditions.read()
    for name in SUITES:
        stage(name, *PY, CLIENTS / "measure.py", current, name)
    stage("preserve", *PY, CLIENTS / "preserve.py", current, soak, OUT / "evidence")
    with (OUT / "release.json").open("xb") as data:
        stage("score", *PY, CLIENTS / "score.py", OUT / "evidence", OUT / "evidence", data=data)


def extras():
    stage("multimodal", "zsh", M / "run.zsh", TEMP / "multimodal")
    docs = TEMP / "archive-documents"
    responses = OUT / "archive-documents.jsonl"
    with (docs / "requests.jsonl").open("rb") as prompts, responses.open("xb") as data:
        stage("archive-documents", ".build/release/lfm3-check", "--documents", stdin=prompts, data=data)
    stage("archive-score", *PY, "evals/long-context/score_documents.py", docs / "answers.json", responses)
    stage("session", *PY, "evals/opencode/verify.py")
    with (OUT / "http-admission.jsonl").open("xb") as data:
        stage("http-admission", "env", f"BENCHMARK_WORK={TEMP}", *PY,
              AIR / "http/admission.py", data=data)
    for name, flags in PREFIX.items():
        with (OUT / (name + ".csv")).open("xb") as data:
            stage(name, *PY, "evals/opencode/prefix.py", *flags, data=data)
    stage("ollama-context", *PY, "evals/long-context/run.py", "ollama", "--output", OUT / "ollama-context.jsonl")
    for name, args in (("preprocess_reference", []), ("vision_reference", ["14","22","evals/reference/image_test_patches.bin","evals/reference/vision_mlx_1422.npy"]),
                       ("image_logits_reference", []), ("audio_features_reference", []),
                       ("audio_encoder_reference", ["249"])):
        stage(name, bench.PYTHON, "-B", "evals/reference/" + name + ".py", *args)
    for name, script, flags in (("listen", "listen_latency", [".build/release/lfm3-check", "--rounds", "2"]),
                                ("names", "listen_names", [TEMP / "voices"])):
        with (OUT / (name + ".jsonl")).open("xb") as data:
            stage(name, *PY, M / (script + ".py"), *flags, data=data)
    for name in ("documents", "linked-documents", "controls"):
        controls = name == "controls"
        plan = TEMP / "documents.json" if controls else Path("evals/regression") / (name + ".json")
        result = stage(name, *PY, "evals/check.py", "development" if controls else "regression",
                       plan, OUT / name, allowed=(0, 1))
        score = json.loads((OUT / name / "score.json").read_bytes())
        if result != int(bool(score["failed_one_based"])):
            raise ValueError("Incomplete document evaluation")
    stage("visual-cache", "env", f"BENCHMARK_WORK={TEMP}", "bash", AIR / "features/replay.sh")
    for name in ("features.csv", "checks.csv"):
        shutil.copyfile(TEMP / "visual-cache" / name, OUT / name)
    shutil.copytree(TEMP / "probes", OUT / "probes",
                    ignore=lambda folder, names: [n for n in names if not n.endswith(".log")])


def main():
    # Spawned bootstrap workers import this module without starting a suite.
    if TIER in ("release", "regression", "smoke"):
        OUT.mkdir()
        shutil.copyfile(OUT.parent / "revision.json", OUT / "revision.json")
    info = json.loads((OUT / "revision.json").read_bytes())
    if TIER == "release":
        from measurement import llama_config
        if info["dirty"] or not info.get("candidateSHA256"):
            raise ValueError("Release requires a clean checkout and a trusted package")
        llama_config()
    if info.get("historicalRuntime") and artifacts.runtime_digest(Path.cwd()) != artifacts.FIRST_RUNTIME:
        raise ValueError("Use v0.1.0 runtime sources for the historic archive")
    info.update(mode=MODE, runtimeSHA256=artifacts.runtime_digest(Path.cwd()),
                model=bench.collect.run.METADATA["checkpointManifestSHA256"],
                mlxModel=bench.check_models(), macOS=output("sw_vers", "-productVersion"),
                swift=output("swift", "--version").splitlines()[0],
                ollama=output("ollama", "--version").splitlines()[-1],
                mlx=bench.mlx_version(TEMP / "mlx-bytecode"),
                python=sys.version.split()[0])
    groups = bench.matrix(MODE != "smoke", TEMP)
    info["workload"] = bench.workload_digest(groups)
    if MODE != "smoke":
        from public_cases import load
        panel = Path(os.environ.get("METALENGINE_PUBLIC", Path.home() / "Dev/Data/MetalEngine/public-v1")).resolve()
        external = load(panel)
        info["publicWorkload"] = bench.workload_digest(external)
    if previous and TIER == "full":
        from results import regressions
        regressions(dict(run=info, schema=1, checks={}), json.loads(Path(previous[0]).read_bytes()))
    battery, power = output("pmset", "-g", "batt"), output("pmset", "-g")
    info["powerSource"] = next((x for x in ("AC Power","Battery Power","UPS Power") if x in battery.splitlines()[0]), "unknown")
    info["lowPowerMode"] = next((s.split()[-1] for s in power.splitlines()
                                 if s.strip().startswith("lowpowermode ")), "unknown")
    (OUT / "revision.json").write_text(json.dumps(info, indent=2))
    (OUT / "power.log").write_text(battery + "\n" + power)
    jobs = [dict(group=g, block=i, engine=e, cases=[t["name"] for t in ts])
            for g, i, e, ts in bench.schedule(groups, MODE != "smoke")]
    plan = dict(requests=jobs, suites=SUITES if MODE != "smoke" else [],
                count=sum(len(j["cases"]) for j in jobs))
    if plan["count"] != (15 if MODE == "smoke" else 412):
        raise ValueError("Unexpected request coverage. Review the plan and comparison contract.")
    if MODE != "smoke":
        plan["external"] = dict(requests=3 * sum(map(len, external.values())),
                                cases=[t["name"] for group in external.values() for t in group])
        plan.update(contextCurve=dict(inputTokens=list(EXCERPTS), outputTokens=128, rounds=3),
                    context=[r["name"] for r in bench.collect.run.fixtures()],
                    mlxAdditional=dict(batches=8, speech=24, context=7),
                    regression=dict(archiveDocuments=22, documents=8, linked=12, controls=40, names=18, live=8),
                    kernelChecks=True, visualCache=True, enduranceMinutes=15)
        plan.update(httpQueue=["four", "late", "native", "two_still_alternate_wording", "admission"], prefix=PREFIX, publicStream32K=True)
        stage("stream-archive", *PY, REVIEW / "score.py")
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2))
    pin_build(info)
    if TIER in ("smoke", "regression", "release"):
        import experiment
        prepared = experiment.prepare(TIER, OUT.parent, TEMP, info, Path(previous[0]) if previous else None)
    if TIER in ("smoke", "regression"):
        return experiment.run(TIER, OUT.parent, info, prepared)
    if MODE != "plan":
        bench.compare(groups, FULL, OUT)
        guard("matrix")
    if MODE != "smoke":
        prepare()
    if MODE == "plan":
        print(f"Validated full plan for {plan['count']} comparison requests, 144 public subset requests, "
              f"{len(EXCERPTS) * len(bench.ENGINES) * plan['contextCurve']['rounds']} context trials "
              f"and {len(SUITES)} release suites.")
        return
    if FULL:
        stage("public-subsets", *PY, "evals/benchmarks/once.py", OUT, OUT / "public", "--external", panel)
        measure_release()
        stage("context-curve", *PY, "evals/benchmarks/context_curve.py", OUT / "context")
        bench.mlx_controls(OUT)
        os.environ["MLX_OMNI_PATH"] = str(bench.MODEL)
        with (OUT / "stream.jsonl").open("xb") as data:
            stage("stream-32k", bench.PYTHON, "-B", REVIEW / "compare.py", data=data)
        with (OUT / "stream.json").open("xb") as data:
            stage("stream-score", *PY, REVIEW / "score.py", OUT / "stream.jsonl", data=data)

        extras()
    guard("report")
    from results import report
    report(OUT, info, groups, Path(previous[0]) if TIER == "full" and previous else None)
    if TIER == "release":
        guard("protocol")
        experiment.run(TIER, OUT.parent, info, prepared)


if __name__ == "__main__":
    with bench.mlx_bytecode(TEMP / "mlx-bytecode"):
        main()

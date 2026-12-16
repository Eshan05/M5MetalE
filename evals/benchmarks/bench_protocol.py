"""Benchmark protocol. Pure scheduling, validation and estimates, independent of macOS."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from operator import itemgetter
from hashlib import sha256
import json
import math
from random import Random
from statistics import median
from context_curve import EXCERPTS

VERSION = 4
SEED = 71503
MARGIN = .03  # practical equivalence band, advisory until calibrated
METAL, OLLAMA, MLX, Q8, LLAMA = "MetalEngine", "Ollama", "MLX-VLM", "MLX-Q8", "llama.cpp"
PRIMARY = (METAL, OLLAMA, MLX)
BF, HEAD, CACHE = "MetalEngine-BF16", "MLX-head", "MLX-cache"
ARMS = {
    METAL: "NVFP4 head, INT8 global KV (media uses BF16 head)",
    OLLAMA: "Ollama native checkpoint defaults",
    MLX: "BF16 head and cache",
    Q8: "NVFP4 head, affine Q8 global KV, BF16 sliding KV",
    LLAMA: "NVFP4 GGUF, BF16 head, FP16 KV",
    BF: "BF16 head, INT8 global KV, FP32 sliding KV",
    HEAD: "NVFP4 head, BF16 cache",
    CACHE: "BF16 head, affine Q8 global KV, BF16 sliding KV",
}


@dataclass(frozen=True)
class Tier:
    short: int
    long: int
    media: int
    video: int
    speech: int
    concurrency: int
    endurance: int


TIERS = {
    "smoke": Tier(1, 0, 1, 0, 0, 1, 0),
    "regression": Tier(4, 2, 3, 2, 0, 2, 0),
    "release": Tier(20, 10, 10, 10, 10, 10, 3),
}

FIXED = {"text-code": 29, "text-explain": 34, **{f"review-{n}": n for n in EXCERPTS}}


def coverage(tier):
    """A shortened fixture list must not silently redefine a successful tier."""
    groups = {"text-code": "short", "text-control": "short", "shapes1024": "media",
              "mixed-amount": "media", "asr-negation": "media"}
    if tier != "smoke":
        groups.update({f"video-{i}": "video" for i in range(4)})
        for n in (EXCERPTS if tier == "release" else (2049, 32585)):
            groups[f"review-{n}"] = "long" if n > 2049 else "short"
    if tier == "release":
        groups["text-explain"] = "short"
        groups.update(dict.fromkeys(("screen-highlight", "spoken-jpeg", "earth-nasa", "ocr768",
                                     "asr-quiet", "asr-paused"), "media"))
    return groups


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def orders(arms, repetitions, seed):
    """Williams design. Each complete cycle balances positions and predecessors."""
    rng = Random(seed)
    arms = list(arms)
    n = len(arms)
    first = [i // 2 if not i % 2 else n - 1 - i // 2 for i in range(n)]
    while repetitions:
        rng.shuffle(arms)
        cycle = [[arms[(i + offset) % n] for i in first] for offset in range(n)]
        rng.shuffle(cycle)
        if n % 2:
            cycle += [list(reversed(row)) for row in cycle]
        yield from cycle[:repetitions]
        repetitions = max(0, repetitions - len(cycle))


def schedule(mode, cases, seed=SEED):
    tier = TIERS[mode]
    rounds = defaultdict(list)
    for name, group in sorted(cases.items()):
        count = getattr(tier, group)
        if group == "video":
            arms = (METAL, MLX)  # silent fixtures only
        elif mode == "release" and name in FIXED:
            arms = tuple(ARMS)
        elif mode == "release" and not name.startswith("asr-"):
            arms = (*PRIMARY, Q8, LLAMA)
        elif mode == "release":
            arms = (*PRIMARY, Q8)
        else:
            arms = PRIMARY
        for block, order in enumerate(orders(arms, count, fingerprint([seed, name]))):
            rounds[block].append(dict(name=name, group=group, block=block, order=order))
    rng = Random(seed)
    plan = []
    for jobs in rounds.values():
        rng.shuffle(jobs)
        plan.extend(jobs)
    return dict(protocol=VERSION, tier=mode, repetitions=asdict(tier), seed=seed,
                context=32768, cache="fresh-worker", warmup="unrelated-12", jobs=plan)


def validate(plan, rows):
    ordered = [(j["name"], j["block"], e) for j in plan["jobs"] for e in j["order"]]
    actual = [(r["name"], r["block"], r["engine"]) for r in rows]
    if actual != ordered or len(set(actual)) != len(ordered) or not ordered:
        raise ValueError("Missing, duplicated or reordered measurement")
    inputs = {}
    for row in rows:
        name = row["name"]
        if inputs.setdefault(name, row["input"]) != row["input"]:
            raise ValueError(f"Unequal input counts for {name}")
        if (name in FIXED) != (row["mode"] == "fixed"):
            raise ValueError("Wrong workload class")
        policy = ("log" if row["engine"] == OLLAMA else
                  "request-local" if row["engine"] in (MLX, HEAD, CACHE, Q8)
                  or row["engine"] == METAL and name not in (*FIXED, "text-control")
                  and not name.startswith(("IFEval-", "RULER-")) else "reported")
        if (row["cachePolicy"] != policy or row["cached"] != (None if policy == "request-local" else 0)
                or row["mode"] not in ("fixed", "natural")):
            raise ValueError("Unverified isolation or mode")
        if any(field in row for field in ("prompt", "text", "audio", "wave", "image", "video")):
            raise ValueError("Private input or reply in public measurements")
        for key in ("wallMS", "footprintMB", "rssMB", "p95MB", "sampledServerMB", "energyMJ", "input", "sampleCount", "warmupMS", "startupWarmMS", "teardownMS"):
            if not math.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(key)
        if row["startupWarmMS"] < row["warmupMS"]:
            raise ValueError("Warmup exceeds total worker startup")
        parts = [row[k] for k in ("cpuMJ", "gpuMJ", "dramMJ")]
        if (not all(math.isfinite(x) and x >= 0 for x in parts)
                or not math.isclose(sum(parts), row["energyMJ"])):
            raise ValueError("Inconsistent energy counters")
        if any(type(row[k]) is not int for k in ("input", "count", "limit")) or not 0 < row["count"] <= row["limit"]:
            raise ValueError("Output budget")
        if row["mode"] == "fixed":
            if (row["count"] != 128 or row["limit"] != 128 or "firstMS" not in row
                    or not math.isclose(row["energyMJ"]/128, row["mjPerToken"])
                    or row["input"] != FIXED[name] or row["expectedInput"] != FIXED[name]
                    or row["correct"] is not None):
                raise ValueError("Wrong fixed-token workload")
        elif type(row["correct"]) is not bool:
            raise ValueError("Unscored natural response")
        if name.startswith("asr-"):
            score = row["wordError"]
            if (score["refWords"] <= 0 or score["wordEdits"] < 0
                    or (score["wordEdits"] == 0) != row["correct"]):
                raise ValueError("Inconsistent transcript score")
        if plan.get("tier") == "release":
            for k in ("before", "after"):
                if not row[k]["ac"] or row[k]["lowPower"] != 0:
                    raise ValueError("Power conditions changed")
            if row["before"]["thermal"] != 0:
                raise ValueError("Non-nominal thermal start")
        if "firstMS" in row and not 0 < row["firstMS"] <= row["wallMS"]:
            raise ValueError("Invalid first text timing")
        if row["mode"] == "fixed":
            marks = row.get("eventsMS", [])
            expected = stream_metrics(marks, row["count"])
            if marks[0] != row["firstMS"] or marks[-1] > row["wallMS"] or any(
                    not math.isclose(row.get(k, -1), v) for k, v in expected.items()):
                raise ValueError("Inconsistent decode or gap measurements")
        elif any(k in row for k in ("eventsMS", "decodeTPS", "p95GapMS")):
            raise ValueError("Unexpected decode statistic")


def stream_metrics(marks, count):
    if (len(marks) != count or count < 2 or not all(math.isfinite(t) and t > 0 for t in marks)
            or any(a >= b for a,b in zip(marks, marks[1:]))):
        raise ValueError("Incomplete or coalesced fixed-length stream")
    return dict(decodeTPS=1000*(count-1)/(marks[-1]-marks[0]),
                p95GapMS=percentile([b-a for a,b in zip(marks, marks[1:])], .95))


def percentile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1]


def describe(values):
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Missing or invalid samples")
    return dict(n=len(values), median=median(values), minimum=min(values), maximum=max(values),
                p95=percentile(values, .95) if len(values) >= 40 else None)


@lru_cache(maxsize=8)
def _draws(n, second=0):
    """Cache only index draws, preserving Random.choices order across the two arms."""
    rng = Random(SEED)
    def draw(size):
        return itemgetter(*rng.choices(range(size), k=size))
    if second:
        return tuple((draw(n), draw(second)) for _ in range(4000))
    return tuple(draw(n) for _ in range(4000))


def paired(control, candidate, higher=False, margin=MARGIN):
    """Resample whole paired blocks. Speedup >1 favors the candidate."""
    if not control or control.keys() != candidate.keys():
        raise ValueError("Unpaired blocks")
    ratios = []
    for key in sorted(control):
        a, b = control[key], candidate[key]
        if not all(math.isfinite(x) and x > 0 for x in (a, b)):
            raise ValueError("Expected finite positive measurements")
        ratios.append(b / a if higher else a / b)
    result = dict(n=len(ratios), ratio=median(ratios), interval=None, verdict="inconclusive")
    result["difference"] = median(candidate[k]-control[k] for k in control)
    if len(ratios) < 10:
        return result
    samples = [median(draw(ratios)) for draw in _draws(len(ratios))]
    return verdict(result, samples, margin)


def verdict(result, samples, margin=MARGIN):
    samples.sort()
    lo, hi = (samples[math.ceil(len(samples)*q)-1] for q in (.025, .975))
    if lo > 1 + margin:
        result["verdict"] = "improvement"
    elif hi < 1 - margin:
        result["verdict"] = "regression"
    elif lo >= 1 - margin and hi <= 1 + margin:
        result["verdict"] = "equivalent"
    result["interval"] = [lo, hi]
    return result


def estimates(estimator, jobs):
    """Offload only large groups of bootstrap jobs, after inference has ended."""
    import __main__
    import os
    workers = min(4, os.cpu_count() or 1)
    if (workers == 1 or not os.path.isfile(getattr(__main__, "__file__", "") or "")
            or sum(min(len(a), len(b)) >= 10 for a,b,_ in jobs.values()) < 128):
        return {key: estimator(*args) for key, args in jobs.items()}

    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        values = pool.map(estimator, *zip(*jobs.values()), chunksize=24)
        return dict(zip(jobs, values, strict=True))


def analyze(plan, rows):
    validate(plan, rows)
    metrics, checks, pairs, controls = {}, {}, {}, {}
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        name, engine = row["name"], row["engine"]
        for key in ("startupWarmMS", "teardownMS", "wallMS", "firstMS", "decodeTPS", "footprintMB", "rssMB", "energyMJ", "mjPerToken",
                    "p95MB", "sampledServerMB", "gpuMJ", "cpuMJ", "dramMJ", "p95GapMS"):
            if key in row:
                groups[name, key][engine][row["block"]] = row[key]
        if row["correct"] is not None:
            if row["correct"]:
                groups[name, "successfulWallMS"][engine][row["block"]] = row["wallMS"]
            ident = f"{name}/{engine}"
            passed = checks.setdefault(ident, dict(passed=0, total=0))
            passed["total"] += 1
            passed["passed"] += int(row["correct"])
            if "wordError" in row:
                for field in ("wordEdits", "refWords"):
                    passed[field] = passed.get(field, 0) + row["wordError"][field]
    counts = Counter((r["name"], r["engine"]) for r in rows)
    samples = {}
    for (name, key), engines in sorted(groups.items()):
        for engine, values in engines.items():
            label = f"{name}/{engine}/{key}"
            samples[label] = list(values.values())
            metrics[label] = describe(samples[label])
            if engine in (METAL, BF, HEAD, CACHE) or METAL not in engines:
                continue
            if (len(values) == counts[name, engine] and values.keys() == engines[METAL].keys()
                    and min(*values.values(), *engines[METAL].values()) > 0):
                pairs[label] = (values, engines[METAL], key == "decodeTPS")
        # Controlled effects change one factor within the same implementation.
        for base, treatment in ((BF, METAL), (MLX, HEAD), (MLX, CACHE), (HEAD, Q8), (CACHE, Q8)):
            if (base in engines and treatment in engines and engines[base].keys() == engines[treatment].keys()
                    and min(*engines[base].values(), *engines[treatment].values()) > 0):
                controls[f"{name}/{treatment} vs {base}/{key}"] = (
                    engines[base], engines[treatment], key == "decodeTPS")
    computed = estimates(paired, pairs | controls)
    return dict(metrics=metrics, checks=checks, samples=samples,
                pairs={k:computed[k] for k in pairs}, precision={k:computed[k] for k in controls})


def independent(old, new, higher=False):
    """Different runs share cases but have no matched thermal blocks."""
    a, b = median(old), median(new)
    result = dict(previousN=len(old), n=len(new), difference=b-a, ratio=None,
                  interval=None, verdict="inconclusive")
    if min(*old, *new) <= 0:
        return result
    result["ratio"] = b/a if higher else a/b
    if min(len(old), len(new)) < 10:
        return result
    samples = []
    for left, right in _draws(len(old), len(new)):
        x = median(left(old))
        y = median(right(new))
        samples.append(y/x if higher else x/y)
    return verdict(result, samples)


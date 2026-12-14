"""Recompute the saved 32K results without loading either engine."""
import hashlib
import json
from pathlib import Path
import statistics as stats
import sys

from compare import METAL, MLX, prompt


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    digest = hashlib.sha256(prompt().encode()).hexdigest()
    pairs = []
    assert len(rows) == 12, "expected six complete pairs"
    for i in range(6):
        group = rows[2*i:2*i+2]
        order = [MLX, METAL] if i % 2 else [METAL, MLX]
        for position, (engine, row) in enumerate(zip(order, group), 1):
            assert (row["pair"], row["position"], row["engine"]) == (i+1, position, engine)
            assert row["inputs"] == 32585 and row["outputs"] == 128
            assert row["prompt_sha256"] == digest and row["reply"].strip()
            assert 0 < row["p95MB"] <= row["processPeakMB"]
            assert min(row["first_ms"], row["decode_s"]) > 0
            # Includes wrapper work and the final output flush. Never drop slow rows.
            row["overhead_ms"] = 1000 * (row["wall"] - row["decode_s"]) - row["first_ms"]
        pairs.append({r["engine"]: r for r in group})

    result = {}
    for engine in (METAL, MLX):
        arm = [p[engine] for p in pairs]
        wall = [r["wall"] for r in arm]
        result[engine] = dict(
            first_median_s=stats.median(r["first_ms"] for r in arm) / 1000,
            first_mean_s=stats.mean(r["first_ms"] for r in arm) / 1000,
            pooled_decode_tps=sum(r["outputs"] - 1 for r in arm) / sum(r["decode_s"] for r in arm),
            wall_mean_s=stats.mean(wall), wall_median_s=stats.median(wall),
            wall_range_s=[min(wall), max(wall)],
            peak_MB=max(r["processPeakMB"] for r in arm),
            distinct_replies=len({r["reply"] for r in arm}),
            max_abs_overhead_ms=max(abs(r["overhead_ms"]) for r in arm))
    m, v = result[METAL], result[MLX]
    saved = [p[MLX]["wall"] - p[METAL]["wall"] for p in pairs]
    result["paired"] = dict(
        wall_s_saved=saved, mean_saved_s=stats.mean(saved), median_saved_s=stats.median(saved),
        metal_first_mean_saved_s=stats.mean(saved[::2]), mlx_first_mean_saved_s=stats.mean(saved[1::2]),
        speedup=v["wall_mean_s"] / m["wall_mean_s"],
        time_saved_pct=100 * (1 - m["wall_mean_s"] / v["wall_mean_s"]),
        peak_saved_pct=100 * (1 - m["peak_MB"] / v["peak_MB"]),
        decode_gain_pct=100 * (m["pooled_decode_tps"] / v["pooled_decode_tps"] - 1),
        first_wins=sum(p[METAL]["first_ms"] < p[MLX]["first_ms"] for p in pairs),
        wall_wins=sum(x > 0 for x in saved),
        identical_replies=sum(p[METAL]["reply"] == p[MLX]["reply"] for p in pairs))
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("trials.jsonl")
    print(json.dumps(score(path), indent=2))

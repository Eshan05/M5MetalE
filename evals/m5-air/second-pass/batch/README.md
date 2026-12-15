# Batched INT8 attention on the M5 Air

**Keep for 2–4 independent LFM3 Omni sessions using INT8 full KV on Apple GPU family 10.** The [dispatcher](../../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) and [shaders](../../../../Sources/MetalEngine/Shaders/lfm3_prepare.metal) share three dispatches per eligible layer for rotation and cache writes, attention, and final reduction. Each request owns its K/V buffers, absolute position, softmax tiles and ring mask. No prefix match is required. Requests with different lengths share a grid without padding to the longest request.

Full attention preserves the per-session tile widths and grouping. The FP32 sliding path also batches once all rows have a complete 256-position window. Shorter windows retain their prior path. Solo decode, FP16 and FP32 full caches, and scheduler defaults keep their previous behavior. Callers must select INT8 explicitly in ContinuousBatch. The media batch command currently uses its FP32 default.

## Decode with all rows active

Aggregate rates are medians of individual runs. Gain is the median of each adjacent pair's throughput ratio minus one. The two summaries can differ. Gaps are nearest-rank p95 milliseconds pooled across the measured steps. All active requests emit together. Here the control runs attention per session whenever the original short path is ineligible.

| Prefix lengths | Control → batched tok/s | Gain | Pairs won | p95 ms | Thermal state |
|---|---:|---:|---:|---:|---|
| 128 × 4 | 287.27 → 294.92 | +2.80% | 7/8 | 16.83 → 15.90 | Fair |
| 113, 251, 1017, 2049 | 283.96 → 291.17 | +1.95% | 6/8 | 16.20 → 16.77 | Fair |
| 512, 1024, 2048, 4081 | 326.59 → 339.69 | +4.20% | 8/8 | 12.66 → 12.13 | Nominal |
| 4080, 8190 | 200.78 → 205.72 | +2.31% | 8/8 | 10.35 → 10.15 | Nominal |
| 249, 1023, 4095 | 282.91 → 292.80 | +3.08% | 8/8 | 11.14 → 10.73 | Nominal |
| 4096 × 4 | 296.52 → 308.82 | +3.89% | 8/8 | 14.00 → 13.54 | Nominal |
| 113, 251, 1017, 2049 repeated | 277.41 → 283.22 | +2.03% | 11/12 | 16.87 → 16.44 | Fair |
| 32640, 4096, 8192, 1023 | 207.89 → 218.14 | +5.61% | 8/8 | 22.20 → 19.95 | Fair |

[Combined path](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/batch/combo.jsonl) uses 48 steps. The [repeat](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/batch/repeat.jsonl) uses 64 after the p95 increase in the second row. The [long run](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/batch/long.jsonl) uses 128 and fills one cache exactly to 32,768. The [earlier full-attention-only screen](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/batch/full.jsonl) won 48/48 pairs, gaining 2.34–3.61% at nominal thermal state. Each screen has its own controls. Temperature and GPU clocks can vary between screens, so these runs do not isolate the incremental effect of adding sliding attention.

## Scheduler including prompt admission

[Burst.swift](Burst.swift) times submission through completion with normal stop IDs. Every control and candidate produced the same sequence for each request. Eight pairs per workload, fair thermal state. [Raw events](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/batch/burst.jsonl) include first emissions and row counts.

| Workload | Control → batched tok/s | Paired gain | Wins | Per-request p95 gap in ms, in submission order |
|---|---:|---:|---:|---|
| Four short prompts, grouped admission | 284.54 → 290.08 | +1.95% | 8/8 | 13.70 → 13.28, remaining three 13.43 → 12.87 |
| Six requests, four slots, cancel second after eight tokens | 130.33 → 130.87 | +0.99% | 6/8 | 134.43 → 135.76, 277.77 → 278.31, 132.27 → 135.36, 18.54 → 17.37, 17.47 → 17.04, 14.56 → 14.44 |

The short run produced 28, 128, 128 and 128 tokens. The refill run produced 64, 8, 26, 60, 45 and 21. These gaps include stalls while new prompts are admitted. The small refill gain is inconclusive and three p95 gaps increased. Neither workload reaches the 415.1 aggregate tok/s goal.

## Method and verification

[Benchmark.swift](Benchmark.swift) uses the first four [archived fixtures](../../../long-context/manifest.json), truncated to the lengths above. It prefills once outside the timer, restores mutable pages, sliding storage, convolution state and positions before each arm, then greedily decodes a fixed number of steps regardless of stop tokens. Timing includes the synchronized decode step and token selection. Every predicted ID and the SHA-256 over all restored regions after decoding must match. The first sliding prototype failed this check by writing keys to temporary storage. The corrected shader writes into each session's own ring. These checks establish equivalence on the recorded inputs. They do not score answer quality or measure energy, peak memory or 15-minute sustained performance.

One warmup per arm per workload, alternating arm order, same process and release build, NVFP4 head, INT8 full KV, FP32 sliding KV. The Mac started on AC. Thermal state is sampled after each arm. All measured samples count.

Run `python3 -B evals/m5-air/second-pass/batch/score.py` at the repository root to verify coverage, parity and summaries. Run `bash evals/m5-air/second-pass/batch/replay.sh` with the local checkpoint and Swift toolchain to measure again. The script builds a temporary source copy with the control switch and writes results under Scratch. The runtime contains no benchmark switch.

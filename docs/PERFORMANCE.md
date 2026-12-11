# M5 Air performance notes

The [project overview](../README.md#results-on-the-m5-air) uses the [December 14 benchmark suite](../evals/m5-air/rerun-2026-12-14/) for Ollama comparisons and a separate [text benchmark](#text-generation-against-mlx-vlm) for MLX-VLM.

[Rebuild the published report or collect new measurements](../evals/m5-air/repro/) with the pinned environment, benchmark inputs and archive checksums.

The comparison uses the same local LFM3 Omni checkpoint and Ollama 0.40.19. Each row names its own workload. The measurements span several revisions. The CLI, streaming API and seven-case replay predate the normalization and grouped-attention changes below. Endurance results identify the layout tested. See the [sample records, commands and timing boundaries](../evals/m5-air/README.md).

## Text generation against MLX-VLM

[Per-request measurements](../evals/m5-air/mlx-vlm-text.csv) cover LFM3 Omni on a 24 GB M5 MacBook Air. MetalEngine used its default NVFP4 output head, INT8 full-attention cache and FP32 sliding cache. MLX-VLM 0.8.4 on MLX 0.32.5 used the same base checkpoint with its native BF16 head and cache.

| Input | Replies per engine | Decode, MetalEngine / MLX-VLM | Median first token | Mean time for 128 tokens |
|---|---:|---:|---:|---:|
| Code and explanation, 29 and 34 tokens | 8 | 100.9 / 83.0 tok/s | 43 / 46 ms | 1.30 / 1.58 s |
| Code review, 2,049 tokens | 4 | 109.7 / 82.2 tok/s | 622 / 874 ms | 1.79 / 2.43 s |
| Code review, 32,585 tokens | 2 | 96.0 / 66.5 tok/s | 16.68 / 16.14 s | 18.00 / 18.06 s |

The first two rows form the 12-reply comparison. With MetalEngine's original BF16 head, pooled decode reached 87.5 tok/s against 82.7 tok/s (+5.8%). With its default head, MetalEngine reached 103.7 tok/s (+25.3%). Four of 12 default replies matched MLX-VLM verbatim. This benchmark measures speed at a fixed output length. At 32K the extra time before MetalEngine's first token largely offset faster decoding.

### Measurement

Each engine ran alone with one 12-token warmup per fresh process. Four balanced blocks alternated prompt order for the standard suite. Two blocks reversed engine order for the long prompt. Each request used greedy decoding and a fresh prompt with no prefix reuse. The CSV includes the previous MetalEngine build as a separate control. Only rows labeled `MetalEngine` and `MLX-VLM` contribute to the README comparison.

- **Decode** divides total tokens after the first by summed first-to-last token seconds. MetalEngine reports streaming rate through the CLI, converted back to seconds. MLX-VLM timestamps native generator yields.
- **Response time** averages wall time around each adapter, including prompt processing and delivery. Median first-token timing uses the CLI stream and native generator respectively.
- **Peak worker memory** takes the largest lifetime physical footprint reported by the [macOS sampler](../evals/m5-air/repro/collect.py) for each engine in the long runs, including warmup. GB are decimal. Percentages use unrounded measurements.

### Prompts

- `text-code` — Write a self-contained Python implementation of topological sorting with detailed comments and include four unit tests.
- `text-explain` — Give a detailed explanation of why SIMD does not make every program faster, with three examples and counterexamples.
- Both review prompts use the `code-review` entry in the [long-context cases](../evals/long-context/cases.json.gz). Set `excerpt` to the Python slice `promptText[184:6887]` for the standard case or `promptText[184:126658]` for the long case. Substitute it verbatim in the middle line below.

```text
Review the following code excerpt.
{excerpt}
Explain the control flow, enumerate at least eight edge cases and give detailed regression tests. Use concrete examples and include test code.
```

## Streaming text over localhost

**104.4 vs 75.6 delivered tokens/s** including prompt processing, first text and HTTP delivery. MetalEngine finished all eight paired requests sooner. Both servers used the same client, four prompts in both orders, matching token counts and 128 output tokens per request.

This is **38.2% higher delivered throughput** with the native NVFP4 head versus Ollama defaults. All eight pairs differed in wording, and every reply hit its length cap. This measures speed at a fixed output budget. It cannot establish task completion or answer quality. [Driver and per-request data](../evals/m5-air/README.md#same-client-over-http)

## Text generation

The 32K decode rates exclude prompt processing. For the three 32,640-token prompts, building the initial prefix took **17.1–17.3 seconds**. With that prefix in memory, time to the first token of the follow-up was **126–181 ms**. Both engines passed **3/7** archived checks. They missed an identifier, a changed decision, an absent fact and an exact JSON format. The [document mode](USAGE.md#answer-questions-about-a-local-document) adds a separate source check. It was off for this comparison.

When a batch shrinks, the M5 now runs short, uncompressed attention for the remaining requests together. Across [20 paired trials per width](../evals/m5-air/sweep/README.md#partial-batch-attention), two active streams went from **179.32 to 185.21 aggregate tok/s** and three from **230.40 to 239.79**. Every paired token sequence matched. Four active streams already used this path.

### Single-stream normalization

On the M5, the prepared decoder now combines residual and normalization work at both boundaries of each feed-forward block. [Matched runs against the previous native path](../evals/m5-air/ffn/) raised throughput from **112.17 to 115.45 tok/s at 4K** and **92.46 to 95.30 tok/s near 32K**. The longer trials reduced p95 token gaps from 11.54 to 10.92 ms. These are cached 128-token replies, separate from the sustained run below.

### Prepared INT8 attention

The M5 now shares cache reads across four query heads from 257 through 8,191 visible positions. The 8,192+ path already did this. [Paired measurements](../evals/m5-air/attention/) on three prompt suffixes showed **1.66% higher throughput at 4,096** and **3.89% at 7,936**, with 5.50% and 7.97% lower estimated GPU energy per token. The 128 generated IDs matched in all 48 pairs. These are comparisons with the previous native dispatch, excluding prefill.

## Sustained 32K decoding

### Four-row layout

The [README chart](../README.md#sustained-32k-decoding) labels each session by its measured average device GPU power over the final ten minutes. The [10.07 W session](../evals/m5-air/rerun-2026-12-14/summary.json), [5.27 W nominal start](../evals/m5-air/unpack-nominal-endurance.json) and [2.62 W warm start](../evals/m5-air/unpack-endurance.json) all used the opt-in four-row projection. These readings describe observed power. The engine did not set wattage limits. Device state and other GPU workloads can affect the readings.

The fastest run in the original series used the opt-in four-row layout. We replayed the same cached prompt with the same binary from two starting states on AC. Each reply consumed the final prompt token and produced 128 predictions. All 998 replies reproduced the saved IDs.

The warm run used less GPU energy per token and delivered fewer tokens per second. These device-wide estimates include other GPU clients. The [power measurements](../evals/m5-air/energy/fused.md#higher-power-replay-of-the-same-build) show why a short peak alone is a poor guide to sustained speed.

### Earlier default layout

![15 minutes of 32K decode on a 24 GB M5 Air. The fused build averaged 71.23 tokens per second, the prior build 77.23 and earlier Ollama 54.18.](../evals/m5-air/fused-endurance.svg)

| Cached 32K fiction task, 15 minutes | [Fused build](../evals/m5-air/fused-endurance.json) | [Previous native](../evals/m5-air/prepared-endurance.json) | [Earlier Ollama](../evals/m5-air/ollama-endurance.json) |
|---|---:|---:|---:|
| Pooled decode | **71.23 tok/s** | 77.23 tok/s | 54.18 tok/s |
| Including resets and first tokens | 71.19 tok/s | 77.19 tok/s | 52.74 tok/s |
| First → last minute | 96.90 → 66.48 | 87.96 → 85.39 | 67.29 → 55.63 |
| Slowest minute | 65.16 tok/s | 65.00 tok/s | 43.26 tok/s |
| p95 between tokens | 17.07 ms | 17.07 ms | 22.39 ms |
| Completed 128-token replies | 501 | 543 | 371 |

**No minute reached 100 tok/s.** The fastest of the 501 timed replies delivered 127 token gaps in 1.28145 seconds (**99.11 tok/s**). GPU timestamps alone crossed 100 tok/s on 32 replies. Zero reached it at the stream callback. The fused run fell 31.4% from the first to last minute. Its slowest minute was 32.8% below the first, missing the 4% consistency goal. The process peaked at 1.76 GB. All 501 replies matched the saved token IDs on this one repeated question, including the known unsupported attribution.

The fused build averaged 31.5% more tok/s than the historical Ollama run and 7.8% fewer than the previous native run. These are separate sessions. Estimated device GPU power averaged 5.31 W during the fused run versus 7.09 W previously. Background activity, device state, prefix handling and transport can differ. The [matched short trials](../evals/m5-air/ffn/) isolate the code change more closely. [Method and measurements](../evals/m5-air/README.md#long-context)

### Earlier four-row trials

The [four-row endurance check](../evals/m5-air/energy/fused.md#integrated-15-minute-check) started with a warmer machine and averaged **55.51 tok/s** at 2.91 W estimated device GPU power. All 391 replies matched. The best minute of that run reached 69.23 tok/s. A [repeat from nominal thermal state](../evals/m5-air/energy/fused.md#repeat-from-nominal-thermal-state) with the same binary averaged **72.97 tok/s**, starting at 96.35 and ending at 56.69. Keep the default for ordinary use until a sustained benefit is clear.

## Images, audio and memory

On the correct image cases the pooled first-response ratio was **1.96×**. The mixed cases reached **1.77×**. Metal times through first token ID and Ollama through first visible text over localhost. That favors Metal. Timing through full response delivery reduced the ratios to **1.92× and 1.75×**. These media runs used a BF16 output head, FP32 KV and a 4K context. Memory covers the native process or the Ollama runner and excludes the Ollama parent.

The broader speech test had different voice and length settings. Metal delivered the first playable chunk sooner in 82 of 95 completed pairs. One additional Metal request reached its frame limit, and the worst startup was slower at 379 vs 247 ms. On a separate evaluation the model still transcribed noise and music as speech. Image and chart questions also exposed errors. Neither OCR reliability nor hallucination prevention is solved.

## How close is this to the M5 limit?

The M5 path shares unpacked weight tiles between SIMD groups for large prompt projections, uses TensorOps for eligible vision projections, packs full-attention KV and overlaps CPU encoding with GPU execution during prepared decoding. The [earlier tuning notes](TUNING-HISTORY.md) show how these paths evolved.

At 32K, a single logical pass over packed matrices, the NVFP4 head and the two caches accounts for about **1.19 GB per generated token**. A steady 100 tok/s would need about **119 GB/s** under that assumption. At 120 tok/s the figure is **143 GB/s** against [Apple's 153 GB/s specification](https://www.apple.com/macbook-air/specs/). Reuse, cache misses, extra reads and unrelated clients all change actual traffic. This estimate cannot establish hardware saturation.

During the paired 32K test, GPU command times accounted for 97.25% of prepared decode time. Eliminating every remaining gap at unchanged GPU time would take 93.18 to about 95.8 tok/s. Further gains need lower GPU time per token or more useful output per pass. Over the final ten minutes of the separate fused endurance run, GPU commands averaged **14.40 ms/token**. With the same time outside GPU commands, reaching 100 tok/s requires about **9.65 GPU ms/token** or a 33% reduction. At the same device GPU power, the budget is about 45 mJ/token compared with 66 measured.

## Engineering targets

1. **Correctness.** Check answers against the requested subject and version. Track incorrect OCR and invented transcripts alongside missed short or quiet speech. Keep these checks separate from raw model accuracy.
2. **Sustained efficiency.** Target 100 tok/s at 32K with less than 4% slowdown. Compare warm and cool starts, final-minute throughput, p95 token gaps and GPU energy per token. Sustained 120 tok/s remains a stretch goal.
3. **Concurrency.** Target 415.1 aggregate tok/s with four active requests at comparable latency. Measure unequal reply lengths separately and check every stream against independent decoding.

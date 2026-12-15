# M5 Air optimization pass, December 13

Development checks on one 24 GB M5 Air, AC power, Low Power Mode off. The timing pairs compare native variants on the same machine. These are repeated fixtures. No new Ollama comparison or holdout evaluation was run. The CSVs preserve measurements, excluding warmups. The experimental builds and Instruments recordings remain local.

## Image preparation

The resize now reads contiguous RGB rows, reuses filter taps across the three channels and divides oversized resizes among up to four workers. Patch packing computes the normalized pixel once for both temporal copies. The source resolution and model input grid are unchanged. Parallelizing every large output also reduced preprocessing time but some 1080p requests took longer end to end. The selected implementation limits parallel work to sources over the existing model pixel budget.

[Per-request measurements](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/sweep/media-pairs.csv) cover six alternating pairs after a warmup per variant on each input. Same BF16 head, FP32 KV, 4K capacity, greedy decoding and suppression. The measured change here is preprocessing alone. The first-token clock starts with bytes in memory and ends at the first sampled ID. Preparation excludes file decoding and tower execution. The 24 pairs produced the same token IDs and stop states.

| Input | Median RGB preparation, old → new | Median time to first ID, old → new |
|---|---:|---:|
| 4,579 × 4,579 Earth image | 222.6 → 45.6 ms | 2,529 → 2,357 ms |
| 1080p highlighted row | 32.0 → 14.7 ms | 1,986 → 1,921 ms |
| 1080p spoken invoice, PNG | 31.1 → 16.3 ms | 2,281 → 2,277 ms |
| 1080p spoken invoice, JPEG | 30.8 → 15.2 ms | 2,122 → 2,124 ms |

Summed original time divided by summed candidate time was 3.45× for preparation, 1.015× through first ID and 1.014× through completion. The first-ID differences were noisy. Each input's paired 95% bootstrap range included a tie when resampling consecutive two-pair blocks. There are only three blocks per input. The photo dominates preparation savings. No reliable mixed latency improvement. High-water memory in a shared process cannot isolate the variants.

From the checkout root, check the current implementation with eight seeded RGB tensors hashed using the earlier scalar implementation on Apple silicon. This covers single-axis and two-axis resizing, no resize and 4K input.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/metal-image-check.XXXXXXXX")
swiftc -O -whole-module-optimization -swift-version 6 -package-name MetalEngine \
  Sources/MetalEngine/Models/LFM3/Vision/VisionImage.swift evals/m5-air/sweep/CheckImage.swift -o "$out/check"
"$out/check"
```

## GPU work

[RMS normalization](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/sweep/rms-pairs.csv) uses one threadgroup barrier. Each SIMD group finishes the same reduction using the shared partial sums. The original used a second barrier after the first SIMD group wrote back the sum. Both shader variants used safe math, 128 threads and the same FP32 inputs. Each timed sample is one GPU command buffer divided by 256 dispatches for small shapes or 30 for the larger shapes. Every measured output matched byte for byte on 16 shapes and operations, including repeated residual accumulation. The small kernel gains do not imply corresponding end-to-end gains.

[Decode trials](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/sweep/decode.csv) used the NVFP4 head, INT8 full KV and 128 generated tokens, with the prepared state restored before every trial. Prompt processing is excluded. The 32K attention sweep used 128, 256, 512 and 1,024 cache positions per tile. Keep 512. The one-barrier pilot specialized four SIMD groups. The integrated shader uses the actual group size. The two 32K pilot comparisons were too variable to establish speedup. Other variants are experimental only.

[Batch confirmation](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/sweep/batch-pairs.csv) used one model with four independent requests and an NVFP4 head, FP32 caches, 8 alternating pairs after warmup. Burst uses four 128-token replies. Mixed uses 64, 96, 128 and 160 tokens. Aggregate throughput is total emitted tokens divided by summed batch wall time. Combining residual and next normalization raised burst throughput from 264.7 to 272.4 tok/s, but device GPU energy rose from 38.75 to 39.23 mJ/token. Uneven throughput was 255.1 versus 254.6 tok/s. The engine retains the original operations. Energy includes unrelated GPU activity. Shared process peaks are cumulative.

Two Instruments captures did not yield usable occupancy, stall or DRAM counters. Device-wide DCS bandwidth histogram bins are diagnostic estimates only. They include other processes and have limited resolution. They cannot determine cache reuse or per-kernel physical traffic. There is no automatic thermal policy change.

## Release checks and sustained performance

The release binary reproduced the four timed media replies. On the separate OCR fixture it still read 4567 instead of 7352. Release-linked greedy decoding matched all 128 archived tokens on each of incident handoff, code review and fiction analysis. The [device samples](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/sweep/release-meters.json) span one prepared reply each after a fresh 32,639-token prefill. They ran in that order at thermal state 1. Rates were 83.78, 83.60 and 63.67 tok/s. These are individual observations with varying GPU performance states, unsuitable for estimating a change against an earlier cold run.

[Alternating the final reduction against the old one](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/sweep/hot-pairs.csv) on the same prepared fiction state yielded 75.93 tok/s original and 74.34 candidate across ten pairs, five wins each. A paired block bootstrap gave −6.5% to +3.1% change in throughput. Equal-length replies give pooled throughput as 1,280 divided by summed seconds per arm. All IDs matched. The observed system thermal-state label stayed the same while GPU P3/P4 residency shifted from near zero to almost the entire interval. The state field is from ProcessInfo. It cannot by itself select a kernel. Device GPU estimates were 79.54 and 79.22 mJ per token respectively. The reduction is simpler and faster in isolated single-row tests, with no demonstrated gain in sustained generation.

For bandwidth estimates, the device read channel in release-meters.json has 32 buckets 4 GB/s apart. Midpoint weighting gives approximately 97, 93 and 71 GB/s in execution order. The highest bucket also catches high readings. The estimates include other workloads, and an independent streaming read previously showed undercounting. No physical bandwidth or cache-hit claim follows from those values.

## Partial batch attention

On December 13, 2026 we extended the existing four-slot Metal attention kernels to two and three active sessions. Each session keeps its own position, keys and values. Only live rows launch threadgroups. The same length, head dimension, cache and sliding-window guards apply. The single-stream and full four-stream paths are unchanged.

| NVFP4 head, 96 generated tokens per request | Aggregate tok/s, previous → grouped | p95 completion (s) | Device GPU mJ/token |
|---|---:|---:|---:|
| Two active, FP32 cache | 179.32 → 185.21 | 1.148 → 1.124 | 44.66 → 43.37 |
| Three active, FP32 cache | 230.40 → 239.79 | 1.353 → 1.289 | 39.50 → 38.81 |

[Timed pairs](partial-batch.csv) come from one release harness with a dispatch toggle. The control uses the per-session path below four rows. Each width had eight initial pairs and twelve confirmation pairs (suffix b), with reversed starting order in confirmation. Each series excluded warmup and alternated which dispatch ran first within adjacent pairs. Grouped attention finished sooner in 15 of 20 pairs at each width. All paired output IDs matched. These are repeated development prompts with correlated timing samples. Two-stream p95 worsened in the initial eight pairs from 1.148 to 1.184 s before improving in confirmation.

Timing starts at prompt encoding and ends at the final scheduler step, including grouped short prefill. The prompts ask for a Python editor and a London travel guide. Three streams add a water-cycle explanation. Sum generated tokens over summed wall seconds. Completion p95 uses the nearest rank of individual final-token times from submission of the whole batch. Energy deltas between consecutive output records include other GPU clients and harness overhead. Recalculate with `python3 -B evals/m5-air/report.py` from the project root.

The unequal workload adds a winter story first and sets limits of 64, 96, 128 and 160. Over eight pairs each, FP32 cache (partial) went from 242.08 to 243.47 aggregate tok/s, INT8 full cache (partialQ) from 223.70 to 225.20. INT8 p95 completion rose from 2.069 to 2.095 seconds. The grouped path only applies to eligible uncompressed layers. These small differences do not establish a general speedup.

The burst and mixed rows record a separate, rejected convolution experiment. Grouping convolution at each step lowered four-stream throughput from 310.90 to 295.14 tok/s with equal 128-token limits. Unequal throughput rose from 245.15 to 249.10, with worse p95 completion. The shipped convolution path stays unchanged.

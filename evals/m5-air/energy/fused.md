# Four-row decoding on the M5 Air

The [four-row option](../../../docs/USAGE.md#experimental-m5-options) reuses input activations across several output rows per SIMD group. The trials below used the NVFP4 vocabulary projection, INT8 full-attention cache, FP32 sliding cache and the same LFM3 Omni weights.

## Variants

Each SIMD group can reuse the input activation when it computes several output rows. That saves some input loads but increases live registers, and the number of groups can fall. We used one isolated release build for the following experiments. No extra weight layout or persistent packed copy was required.

| Mode | SwiGLU rows | Down rows | Down threads/group | Vocabulary rows | Square projection rows |
|---:|---:|---:|---:|---:|---:|
| 0, ordinary | 1 | 1 | 256 | 1 | 1 |
| 1, existing paired option | 2 | 2 | 256 | 2 | 1 |
| 2 | 2 | 2 | 128 | 2 | 2 |
| 3 | 2 | 2 | 128 | 4 | 2 |
| 4 | 2 | 4 | 64 | 4 | 2 |
| 5 | 4 | 4 | 64 | 4 | 2 |

Rows are per SIMD group. Square projections here are 2,048 × 2,048 GEMVs. The combined QKVG dispatch stayed unchanged. We compared the gate, down, square and vocabulary outputs with seeded inputs and real weights across all layers. All 2,165,760 FP32 values across the five alternatives matched mode 0 byte for byte.

## Method

One excluded warmup per prompt and variant. Each timed reply restored rolling state and cache position, consumed the last input and generated 128 predictions. Timing includes first prediction and excludes prefill and state restore. Equal-length reply throughput is total tokens divided by summed generation seconds. The 15-minute rate instead uses 127 within-reply intervals per reply. P95 pools those intervals. GPU energy comes from the device-wide IOReport mJ counter, which includes other applications. The driver compares every generated ID sequence with the stored digest. All measured replies count.

Variant order rotates every two rounds and reverses within each pair of rounds. The intervals resample these two-round blocks within each prompt 5,000 times. Four blocks per confirmation prompt, shared controls, changing power states and selection across alternatives limit inference. Use the results to decide what deserves more testing. The shorter comparisons do not predict a 15-minute rate.

Run `python3 -B evals/m5-air/energy/score_energy.py` from the checkout root to validate and rescore the compact records. The mode numbers in this file are specific to the fused experiments.

## Confirmation

The [four-way comparison](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/energy/fused-verify.jsonl) ran eight rounds on code review and eight on fiction. Both were excluded from the incident screen. Mode 0 is the common control. Mode 1 tests the existing paired option on the current build. Mode 4 uses four rows only for the down and vocabulary projections.

| Mode | Code review tok/s | Fiction tok/s | Pooled tok/s | Device GPU mJ/token | Pooled p95 ms |
|---|---:|---:|---:|---:|---:|
| 0 | 66.83 | 59.68 | 63.05 | 65.68 | 18.30 |
| 1 | 70.43 | 60.96 | 65.35 | 62.10 | 18.40 |
| 2 | 71.39 | 58.84 | 64.51 | 62.60 | 18.03 |
| 4 | 71.60 | 61.87 | 66.38 | 62.32 | 18.00 |

Against 0, mode 4 gained 5.28% throughput (descriptive 95% interval +1.68 to +8.99%) and saved 5.12% estimated device GPU energy per token (+2.39 to +7.92%). Code review p95 fell from 17.72 to 16.12 ms. Fiction p95 rose from 18.64 to 20.33 ms. The pooled summaries obscure this difference. Mode 2 did worse on fiction throughput and p95. Mode 1 reduced energy and gained 3.65% throughput with a slight p95 increase on both prompts.

## Packed weight unpacking

This optimization applies only to the four-row layout. It aligns two E2M1 nibbles at once, extracts both signs and magnitudes with shifts and masks, and restores their order before the two FP32 dot products. It runs on the paired SwiGLU inputs, four-row down projections and NVFP4 output head. The square projections keep their original unpacking. No new persistent buffers, changes in precision or prompt-dependent choices.

The [isolated screen](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/energy/unpack.csv) used 24 real paired gates and down projections plus the vocabulary head, seeded activations and safe math. We excluded two warmups and rotated and reversed the order across 36 rounds. Mode 0 replicates bytes by multiplication. Modes 1–3 shift sign and magnitude independently, align signs first, or mask before shifting. Modes 4 and 5 fix the gate block count in modes 1 and 0. Mode 2 had the lowest median GPU time, 6.1753 ms versus 6.2158 ms for mode 0, winning 32 of 36 rounds. The 0.65% difference is small. Mode 4 was within 0.001 ms of mode 2. The GPU check covered every 16-bit pattern in each half of the word using a permutation for the upper half, and compared all projected outputs byte for byte. It did not enumerate all 2³² combinations.

In the [32K confirmation](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/energy/unpack.jsonl) mode 0 is the original four-row layout and mode 1 is that layout with screen winner 2. These mode numbers are local to this comparison. Eight alternating pairs per prompt, one excluded warmup per arm per prompt, 128 predictions from the same restored state. Time includes the first prediction and excludes restore and prefill. All 6,144 measured IDs matched archived outputs. The release build independently reproduced the three replies, and projection outputs with the shipped shader matched the old shader byte for byte.

| Prompt | Original → new tok/s | Speed change and descriptive 95% interval | GPU mJ/token | P95 gap in ms |
|---|---:|---:|---:|---:|
| Incident handoff | 58.67 → 61.41 | +4.67% [−0.11, +9.76] | 55.17 → 52.47 | 19.21 → 19.56 |
| Code review | 48.23 → 54.01 | +11.98% [+7.54, +21.23] | 55.28 → 53.04 | 42.12 → 29.82 |
| Fiction analysis | 57.25 → 57.73 | +0.83% [−2.19, +3.96] | 54.35 → 49.95 | 20.04 → 19.99 |
| Pooled | 54.30 → 57.56 | **+5.99% [+3.03, +9.59]** | **54.93 → 51.82** | **24.05 → 20.82** |

The new path won 18 of 24 pairs. All stalls count, including a 107 ms code review gap on the original path. Omitting one two-round block at a time left a pooled gain of 4.15–6.86%. Estimated device GPU energy per token fell 5.67% [3.51, 7.83]. Estimated DRAM energy was essentially unchanged at 48.64 → 48.65 mJ/token. The larger gain in the short replay than in the isolated screen could reflect stalls or shared system load. Only code review individually showed a clear speed gain. Recompute with `python3 -B evals/m5-air/energy/score_energy.py`.

## Higher-power replay of the same build

On December 13, 2026, we repeated the 900-second run after the M5 Air returned to nominal thermal state. We byte-checked the executable, bundled shaders and input fixture against the earlier warm run. Both used AC, Low Power Mode off, the four-row layout with paired unpacking, NVFP4 head, INT8 full KV and FP32 sliding KV. One stream repeatedly restored 32,639 cached tokens, consumed the last prompt token and predicted 128 tokens. One warmup was excluded. We left GPU power management to macOS.

| Single stream near 32K | [Nominal start](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/unpack-nominal-endurance.json) | [Warm start](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/unpack-endurance.json) |
|---|---:|---:|
| First minute | 97.86 tok/s at 10.28 W | 60.94 tok/s at 3.20 W |
| First five minutes | 95.75 tok/s at 9.85 W | 57.30 tok/s at 2.86 W |
| Final ten minutes | 81.02 tok/s at 5.27 W | 55.11 tok/s at 2.62 W |
| Last minute | 73.78 tok/s at 4.30 W | 54.03 tok/s at 2.49 W |
| **15 minutes pooled** | **85.93 tok/s at 6.79 W** | **55.84 tok/s at 2.70 W** |
| Including resets and first tokens | 85.89 tok/s | 55.82 tok/s |
| Fastest 128-token reply | 98.61 tok/s | 68.49 tok/s |
| Replies at or above 100 tok/s | 0/605 | 0/393 |
| Minutes at or above 100 tok/s | 0/15 | 0/15 |
| P95 gap | 13.84 ms | 20.03 ms |
| Estimated device GPU mJ/token | 79.10 | 48.40 |
| Peak physical footprint | 1,761 MB | 1,761 MB |

The fastest minute was the first. The highest minute-average GPU power was 10.65 W in minute two, at 97.58 tok/s. At minute one’s 10.22 ms wall time per prediction, reaching 100 needs a 0.22 ms reduction. By minute fifteen the gap was 3.56 ms. All 605 replies matched the saved IDs, including the known attribution error. The workload measures decode on a fixed prefix, not prompt ingestion or answer quality.

Pool 127 intervals per reply and group by start time. The best reply uses 127 divided by the time from first through final prediction. The first five minutes use starts below 300 seconds. The same 1 Hz monitor recorded device-wide GPU energy including other applications. Sampling calls took about 0.26% of elapsed time on the nominal-start run. Energy estimates are approximate, especially near window boundaries. Temperature, clocks and background work can change together. This pair demonstrates the range observed on one machine and cannot isolate wattage as the cause or predict a power setting that would deliver 100 tok/s.

## Try the integrated layout

Select `./metal chat --four-rows`. The three choices are the default (0), `--paired-rows` (1) and `--four-rows` (4). The last two are mutually exclusive and require Apple GPU family 10. The same flags work on run, bench and serve. With the BF16 head, only the NVFP4 projections change. Timing here used the NVFP4 head.

The release build uses the [projection dispatcher](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) and the [generic SIMD kernel](../../../Sources/MetalEngine/Shaders/nvfp4_gemv.metal) specialized to four rows. The short comparisons switched layouts at runtime in an experimental binary. The CLI fixes one layout at model creation. For the 15-minute cached test use the [endurance commands](../README.md#long-context).

### Compare shipped GPU projections

After running the [four-row endurance command](../README.md#long-context), reuse its testable release build from the repository root. This [projection check](verify_unpack.swift) exercises both library configurations with identical inputs, dispatch geometry and weights. The control dispatches the four-row kernels with the old unpacker. On the M5 Air all 361,472 FP32 values across the paired gates, down projections and vocabulary output matched byte for byte.

```sh
release="$out/four/build/release"
swiftc -swift-version 6 -O -I "$release/Modules" evals/m5-air/energy/verify_unpack.swift \
  "$release"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/four/verify-unpack"
"$out/four/verify-unpack"
```

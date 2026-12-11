# Fused decoder under sustained load on M5 Air

On December 13 the default single-request build averaged **71.23 tok/s** over [15 minutes](../fused-endurance.json). The 32,640-token cached fiction replay reached 96.90 in minute one and 66.48 in minute fifteen. The slowest minute averaged 65.16. All 501 replies matched the saved 128-token reference. These repetitions include a known unsupported attribution. Correct answer quality remains a separate question.

The [subsequent GPU profile](../profile/README.md#32k-profile-after-fusion-under-load) placed nearly half of sampled GPU time in the feed-forward layers. We investigated activation reuse and CPU handoff separately. No change in model, precision, cache length or sampling. No draft model or answer reuse. All variants used the default NVFP4 vocabulary projection, INT8 full KV, FP32 sliding KV and the fused normalization path. These are development inputs from this same laptop.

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

## First comparisons

The [six-way screen](fused-screen.jsonl) used incident handoff for six rounds. Mode 2 had the lowest estimated GPU energy, 59.18 versus 63.43 mJ/token, and gained 1.75% in pooled throughput. Mode 4 had the highest rate, 65.32 versus 61.94 tok/s, just above mode 1 at 65.29. We selected 2 by energy, subject to throughput and p95 limits, and added 4 as an exploratory speed candidate.

A [separate comparison](fused-queue.jsonl) tested an extra queued GPU command at the default geometry. Mode 6 reads the last selected ID directly on the GPU and keeps alternate convolution history so one pending step can be discarded after a stop or cancellation. It passed 36 split, stop, callback and resume checks at 255, 1,023 and 4,096 input tokens. Across eight incident pairs the rate went from 75.32 to 71.78 tok/s (−4.70%, descriptive interval −12.70 to +2.59%). P95 went from 17.06 to 17.91 ms. Estimated device GPU energy fell from 72.36 to 67.36 mJ/token. No further speed confirmation was warranted.

## Method

One excluded warmup per prompt and variant. Each timed reply restored rolling state and cache position, consumed the last input and generated 128 predictions. Timing includes first prediction and excludes prefill and state restore. Equal-length reply throughput is total tokens divided by summed generation seconds. The 15-minute rate above instead uses 127 within-reply intervals per reply. P95 pools those intervals. GPU energy comes from the device-wide IOReport mJ counter, which includes other applications. The driver compares every generated ID sequence with the stored digest. All measured replies count.

Variant order rotates every two rounds and reverses within each pair of rounds. The intervals resample these two-round blocks within each prompt 5,000 times. Four blocks per confirmation prompt, shared controls, changing power states and selection across alternatives limit inference. Use the results to decide what deserves more testing. The shorter comparisons do not predict a 15-minute rate.

Run `python3 -B evals/m5-air/energy/score_energy.py` from the checkout root to validate and rescore the compact records. The mode numbers in this file are specific to the fused experiments.

## Confirmation

The [four-way comparison](fused-verify.jsonl) ran eight rounds on code review and eight on fiction. Both were excluded from the incident screen. Mode 0 is the common control. Mode 1 tests the existing paired option on the current build. Mode 4 uses four rows only for the down and vocabulary projections.

| Mode | Code review tok/s | Fiction tok/s | Pooled tok/s | Device GPU mJ/token | Pooled p95 ms |
|---|---:|---:|---:|---:|---:|
| 0 | 66.83 | 59.68 | 63.05 | 65.68 | 18.30 |
| 1 | 70.43 | 60.96 | 65.35 | 62.10 | 18.40 |
| 2 | 71.39 | 58.84 | 64.51 | 62.60 | 18.03 |
| 4 | 71.60 | 61.87 | 66.38 | 62.32 | 18.00 |

Against 0, mode 4 gained 5.28% throughput (descriptive 95% interval +1.68 to +8.99%) and saved 5.12% estimated device GPU energy per token (+2.39 to +7.92%). Code review p95 fell from 17.72 to 16.12 ms. Fiction p95 rose from 18.64 to 20.33 ms. The pooled summaries obscure this difference. Mode 2 did worse on fiction throughput and p95. Mode 1 reduced energy and gained 3.65% throughput with a slight p95 increase on both prompts.

## Fiction follow-up

Because of the fiction p95 increase, we ran [24 fresh pairs](fused-follow.jsonl) of modes 0 and 4 only, alternating the order. This keeps the prompt and length constant while measuring at a different time under load. Throughput rose from **55.89 to 59.09 tok/s** (+5.73%, descriptive interval +4.19 to +7.29%). GPU energy fell from **60.27 to 57.38 mJ/token** (−4.80%, savings interval +3.52 to +6.11%). P95 fell from **20.41 to 18.72 ms**. Its direction changed between comparisons. Keep the option experimental.

The four short experiments cover 164 measured replies, 20,992 IDs. Each reply matched its reference. The same input is repeated within each workload. The known answer-quality issues still apply. The short measurements include no Ollama trial.

## Integrated 15-minute check

![Four rows, default native and historical Ollama runs at 32K](../four-endurance.svg)

The [integrated four-row run](../four-endurance.json) followed the other experiments. It started at fair thermal state and all measured replies ended at fair. The [default run](../fused-endurance.json) started at nominal. Both used AC with Low Power Mode off. Device GPU power averaged 2.91 W in the four-row run and 5.31 W in the default run. These runs describe two observed sessions. They cannot isolate a kernel change.

| 32K replay | Default | Four rows |
|---|---:|---:|
| Pooled tok/s | 71.23 | 55.51 |
| Including first token and state restore | 71.19 | 55.49 |
| First → final minute | 96.90 → 66.48 | 69.23 → 51.52 |
| Slowest minute | 65.16 | 51.52 |
| Minutes reaching 100 tok/s | 0/15 | 0/15 |
| P95 gap | 17.07 ms | 20.28 ms |
| Peak physical footprint | 1,761 MB | 1,781 MB |
| Replies matching the saved IDs | 501/501 | 391/391 |

The four-row run averaged 18.17 GPU ms/token over its last ten minutes. At unchanged time outside the GPU, a sustained 100 tok/s there would require a 47% reduction in GPU time. The opt-in geometry helped in paired trials. It has yet to demonstrate a sustained advantage.

## Repeat from nominal thermal state

The [second four-row run](../four-retry-endurance.json) began about two hours later with the same executable, Metal resources and fixture verified byte for byte. It used AC power with Low Power Mode off and began at nominal thermal state. We kept the same 900-second timer, one warmup, 32,639 cached input tokens plus the final input, and 128 predictions per reply. Pooled decode counts the 127 within-reply gaps. Minutes group replies by start time.

| Four-row run | Earlier, fair start | Repeat, nominal start |
|---|---:|---:|
| Pooled tok/s | 55.51 | **72.97** |
| Wall tok/s including resets | 55.49 | 72.93 |
| First → final minute | 69.23 → 51.52 | 96.35 → 56.69 |
| Slowest minute | 51.52 | 53.78 |
| P95 token gap | 20.28 ms | 18.34 ms |
| Peak physical footprint | 1,781 MB | 1,762 MB |
| Estimated device GPU power | 2.91 W | 5.62 W |
| Replies matching the saved IDs | 391/391 | 514/514 |

Neither run reached 100 tok/s for a full minute. The second run fell 41.2% from first to final minute. Its final ten minutes averaged 64.47 tok/s with 14.81 GPU ms per prediction. At the observed 0.72 ms outside GPU commands per prediction, the 10 ms goal would require cutting GPU time by about 37%. The slowest minute had a 38.28 ms p95 and is included. These separate sessions demonstrate run variability. Starting state, background activity and power differed. This comparison cannot establish a code improvement or quantify the effect of temperature alone.

## Packed weight unpacking

The next change applies only to the four-row layout. It aligns two E2M1 nibbles at once, extracts both signs and magnitudes with shifts and masks, and restores their order before the two FP32 dot products. It runs on the paired SwiGLU inputs, four-row down projections and NVFP4 output head. The square projections keep their original unpacking. No new persistent buffers, changes in precision or prompt-dependent choices.

The [isolated screen](unpack.csv) used 24 real paired gates and down projections plus the vocabulary head, seeded activations and safe math. We excluded two warmups and rotated and reversed the order across 36 rounds. Mode 0 replicates bytes by multiplication. Modes 1–3 shift sign and magnitude independently, align signs first, or mask before shifting. Modes 4 and 5 fix the gate block count in modes 1 and 0. Mode 2 had the lowest median GPU time, 6.1753 ms versus 6.2158 ms for mode 0, winning 32 of 36 rounds. The 0.65% difference is small. Mode 4 was within 0.001 ms of mode 2. The GPU check covered every 16-bit pattern in each half of the word using a permutation for the upper half, and compared all projected outputs byte for byte. It did not enumerate all 2³² combinations.

In the [32K confirmation](unpack.jsonl) mode 0 is the original four-row layout and mode 1 is that layout with screen winner 2. These mode numbers are local to this comparison. Eight alternating pairs per prompt, one excluded warmup per arm per prompt, 128 predictions from the same restored state. Time includes the first prediction and excludes restore and prefill. All 6,144 measured IDs matched archived outputs. The release build independently reproduced the three replies, and projection outputs with the shipped shader matched the old shader byte for byte.

| Prompt | Original → new tok/s | Speed change and descriptive 95% interval | GPU mJ/token | P95 gap in ms |
|---|---:|---:|---:|---:|
| Incident handoff | 58.67 → 61.41 | +4.67% [−0.11, +9.76] | 55.17 → 52.47 | 19.21 → 19.56 |
| Code review | 48.23 → 54.01 | +11.98% [+7.54, +21.23] | 55.28 → 53.04 | 42.12 → 29.82 |
| Fiction analysis | 57.25 → 57.73 | +0.83% [−2.19, +3.96] | 54.35 → 49.95 | 20.04 → 19.99 |
| Pooled | 54.30 → 57.56 | **+5.99% [+3.03, +9.59]** | **54.93 → 51.82** | **24.05 → 20.82** |

The new path won 18 of 24 pairs. All stalls count, including a 107 ms code review gap on the original path. Omitting one two-round block at a time left a pooled gain of 4.15–6.86%. Estimated device GPU energy per token fell 5.67% [3.51, 7.83]. Estimated DRAM energy was essentially unchanged at 48.64 → 48.65 mJ/token. The larger gain in the short replay than in the isolated screen could reflect stalls or shared system load. Only code review individually showed a clear speed gain. Recompute with `python3 -B evals/m5-air/energy/score_energy.py`.

## Endurance after unpacking change

The [integrated release replay](../unpack-endurance.json) used the same 32,640-token cached fixture on AC with Low Power Mode off. The OS reported fair thermal state at warmup. All 393 replies (50,304 predictions) matched the original IDs. Repeating an answer with a known attribution error checks stability only.

| 15 minutes at 32K | Four rows with paired unpacking |
|---|---:|
| Pooled decode | **55.84 tok/s** |
| Wall rate including resets | 55.82 tok/s |
| First → final minute | 60.94 → 54.03 tok/s |
| Slowest minute | 53.76 tok/s |
| P95 token gap | 20.03 ms |
| Peak physical footprint | 1,761 MB |
| Estimated device GPU power | 2.70 W |
| Estimated device GPU energy per token | 48.40 mJ |

No full minute reached 100 tok/s. During the last ten minutes, throughput averaged 55.11 tok/s. Per prediction the GPU occupied 17.74 ms, with 0.41 ms left outside GPU execution on the wall clock. At that overhead the GPU must reach 9.59 ms for 100 tok/s, a 45.9% cut. The four-row endurance sessions ran separately under different power and thermal conditions. They cannot isolate the effect of the new shader. The paired measurements above address short-run differences only.

## Higher-power replay of the same build

On December 13, 2026, we repeated the 900-second run after the M5 Air returned to nominal thermal state. We byte-checked the executable, bundled shaders and input fixture against the earlier warm run. Both used AC, Low Power Mode off, the four-row layout with paired unpacking, NVFP4 head, INT8 full KV and FP32 sliding KV. One stream repeatedly restored 32,639 cached tokens, consumed the last prompt token and predicted 128 tokens. One warmup was excluded. We left GPU power management to macOS.

| Single stream near 32K | [Nominal start](../unpack-nominal-endurance.json) | [Warm start](../unpack-endurance.json) |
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

The release build uses the [projection dispatcher](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) and the [generic SIMD kernel](../../../Sources/MetalEngine/Shaders/nvfp4_gemv.metal) specialized to four rows. The short comparisons switched layouts at runtime in an experimental binary. The CLI fixes one layout at model creation. For the 15-minute cached test use the [endurance commands](../README.md#long-context). The local experiment directory retains the comparison driver, per-token records, device counters and prototype code. The repository scorer verifies the compact records without that directory.

### Compare shipped GPU projections

After running the four-row endurance command above, reuse its testable release build from the repository root. This [projection check](verify_unpack.swift) exercises both library configurations with identical inputs, dispatch geometry and weights. The control dispatches the four-row kernels with the old unpacker. On the M5 Air all 361,472 FP32 values across the paired gates, down projections and vocabulary output matched byte for byte.

```sh
release="$out/four/build/release"
swiftc -swift-version 6 -O -I "$release/Modules" evals/m5-air/energy/verify_unpack.swift \
  "$release"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/four/verify-unpack"
"$out/four/verify-unpack"
```

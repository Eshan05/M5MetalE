# M5 Air performance

[Published comparisons](../README.md#results-on-the-m5-air) · [Recorded workloads](../evals/m5-air/) · [Run the suite](../evals/benchmarks/)

## Single-pass comparison

The original three-engine comparison, decode and energy charts, media comparison and answer scores in the [README](../README.md) use [278 measurements](../evals/m5-air/observations.csv) from one packaged worker with [recorded hashes](../evals/m5-air/observations.json). The main matrix has 134 observations. Another 144 cover [48 external prompts](../evals/benchmarks/#diagnostic-coverage). MetalEngine, Ollama 0.40.19 and MLX-VLM 0.8.4 each received one timed request per supported case after warmup. The machine was on AC during the comparison. Engine order was fixed. These observations describe a single pass and do not estimate run-to-run variability.

- **Text.** The eight code prompts use 128 output tokens. MetalEngine uses the NVFP4 head with INT8 full-attention cache. MLX-VLM uses its converted checkpoint with a BF16 head and cache. The chart uses decode rates from the engine adapters. Complete response time includes prompt processing. The 2K case ran with the shorter prompts and the other seven lengths ran with a 32K context.
- **Media.** The image mean includes shapes1024, screen-highlight, ocr768 and earth-nasa. All three engines passed three of those four and both spoken variants, mixed-amount and spoken-jpeg. The mean includes the failed answer. Each memory figure is the highest worker lifetime physical footprint observed during these six requests. Other media inputs can produce larger peaks.
- **Energy.** Device-wide GPU, DRAM and CPU estimates come from [IOReport](../evals/m5-air/repro/counters.py). The text denominator is 384 tokens across text-code, text-explain and review-2049. Media totals are averaged over requests, including misses. Other processes contribute to the counters.
- **Quality.** The external panel uses local scoring. Swift compilation overlapped part of the external long-context panel. Use that panel for answer checks only. All prompts, audio, images and generated answers stay outside Git.

### MLX-VLM Q8

The two MLX-VLM columns in the README use the same MetalEngine measurements from the precision comparison below. The Ollama column uses the three-engine comparison above. All three ran the same 17 cases with one warmup per worker. The [51 observations](../evals/m5-air/mlx-q8.csv) use the same release binary and checkpoint hashes as the main comparison. The [schedule](../evals/m5-air/mlx-q8.json) rotates engine order by block. Each 32K review started in a fresh worker after warmup.

| Workload | MetalEngine | MLX-VLM BF16 | MLX-VLM NVFP4 + Q8 |
|---|---:|---:|---:|
| Decode at 256 tokens | 120.6 tok/s | 84.6 tok/s | 111.1 tok/s |
| Decode at 32K | 93.9 tok/s | 51.2 tok/s | 60.6 tok/s |
| 2K review · full reply | 1.64 s | 2.37 s | 2.10 s |
| 32K review · first text | 15.86 s | 22.16 s | 22.72 s |
| 32K review · full reply | 17.21 s | 24.64 s | 24.81 s |
| Image question | 1.01 s | 1.03 s | 1.04 s |
| Spoken question + image | 1.28 s | 1.46 s | 1.46 s |
| 32K review · peak memory | 1.63 GB | 5.04 GB | 6.84 GB |
| Media · peak memory | 1.89 GB | 5.45 GB | 5.71 GB |
| Text energy per token | 168.9 mJ | 198.9 mJ | 201.7 mJ |

At 32K, the quantized configuration saved 0.38 s generating the remaining 127 tokens but took 0.55 s longer to return the first token. The 0.17 s difference in total time is under 1% in a single pass.

The [experimental MLX-VLM adapter](../evals/benchmarks/vlm.py) keeps BF16 input embeddings and sliding caches. It builds a separate NVFP4 output projection and uses affine 8-bit KV groups of 32 for all six global layers. MetalEngine uses symmetric INT8 global KV, FP32 sliding attention and an NVFP4 text head. Its media worker keeps the BF16 head. All three configurations passed five of six media questions and missed the same OCR question. Code reviews have a fixed output budget and no quality score.

With the [benchmark environment](../evals/benchmarks/#single-observations-and-public-subsets) and a tested package, run `python3 -B evals/benchmarks/once.py "$out/full" "$out/mlx-q8" --mlx-q8` from the checkout root.

### Additional measurements

The [client results](../evals/m5-air/details.json) include the packaged HTTP queue, serial HTTP, admission, prefix cache, live transcription and OpenCode checks. The native batch and synthesis clients link against the engine library and have their own executable hashes. Four-client HTTP throughput includes prompt processing. The separate native batch chart shows one burst per engine and configuration. Each pair of cache trials checks the generated events for equality.

The speech client drops the warmup and compares the first playable chunk on twelve prompts per engine. The 95th percentile uses nearest rank. Synthesis speed divides total audio duration by elapsed synthesis time. The endurance chart combines three earlier 15-minute sessions, independently of the single-pass results.

## Repeated benchmarks

The results below describe earlier builds. [Concurrency](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/batch.svg) · [Media](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/media.svg) · [Speech](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/speech.svg) · [Sustained decode](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/four-row-replays.svg)

The [release replay](../evals/m5-air/rerun-2026-12-14/) compares MetalEngine and Ollama 0.40.19 on the same LFM3 Omni checkpoint. The MLX-VLM tests below use separate clients and precision settings. All results are specific to the workload and build measured.

## Decode speed by context length

The [README chart](../evals/m5-air/overview.svg) plots one observation per input length from the single pass above. The earlier repeated sweep below reports the median of three trials per length. The percentage compares MetalEngine with the faster of the two other engines at 32,585 tokens. It uses unrounded rates. [All 72 measurements](../evals/m5-air/context.csv) include the actual input count, output count, decode rate and a SHA-256 digest of the answer.

- **Workload.** One active request at a time. The [runner](../evals/benchmarks/context_curve.py) varies the length of the same [code review](#prompts) and requires 128 generated tokens from every engine. The 2K and 32K labels represent 2,049 and 32,585 input tokens. This measures generation speed after prefill. It does not grade the answers.
- **Order.** Each round starts three fresh workers, one at a time, rotating which engine runs first. All engines see the same order within a round. Lengths ascend in the first round, descend in the second, then start at 4K and wrap around in the third. A separate compass question runs before each timed request. Ollama can still reuse earlier prompt prefixes.
- **Timers.** The [comparison adapters](../evals/benchmarks/compare.py) use MetalEngine’s CLI token stream, Ollama’s reported `eval_count / eval_duration` and MLX-VLM’s `generate_step` yields. The CLI and MLX-VLM divide 127 intervals by first-to-last token time. Engine-specific timers can differ, particularly for near ties.
- **Setup.** The 24 GB M5 MacBook Air ran on battery with Low Power Mode off, macOS 26.6, MetalEngine [runtime b942557](https://github.com/Eshan05/M5MetalE/tree/b942557a59806256f9ea1a4a624ca116a84a4680/Sources), Ollama 0.40.19 and MLX-VLM 0.8.4 on MLX 0.32.5. MetalEngine used its NVFP4 head and INT8 full-attention cache. Ollama used its installed LFM3 Omni checkpoint and a 32,768-token context. MLX-VLM used the pinned conversion with its native BF16 head and cache.

With the [benchmark environment](../evals/benchmarks/#provision-a-dedicated-runner) ready, run from the checkout root. The full M5 job also records these 24 medians for regression comparisons.

~~~sh
swift build -c release
out=$(mktemp -d "$HOME/Dump/Scratch/metal-context.XXXXXXXX")
python3 -B evals/benchmarks/context_curve.py "$out/run"
~~~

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

The [serial server comparison](../evals/m5-air/README.md#same-client-over-http) timed four prompts in both orders. Each engine delivered 1,024 tokens across eight requests. Dividing by the total wall time, including prompt processing and HTTP delivery, gives **111.6 tok/s for MetalEngine and 84.1 for Ollama**. All eight replies differed in wording and reached the output cap. [Continuous batching](../evals/m5-air/http/) uses a separate four-client test.

## Text generation

The [32K replay](../evals/m5-air/rerun-2026-12-14/#correctness-and-concurrency) reproduced all seven archived sequences. Three passed the task checks. The other four missed an identifier, a revised decision, an absent fact or an exact output format. The optional [source check](USAGE.md#answer-questions-about-a-local-document) was off. Cached decode rates exclude prompt processing.

When a batch shrinks, the M5 now runs short, uncompressed attention for the remaining requests together. Across [20 paired trials per width](../evals/m5-air/sweep/README.md#partial-batch-attention), two active streams went from **179.32 to 185.21 aggregate tok/s** and three from **230.40 to 239.79**. Every paired token sequence matched. Four active streams already used this path.

### Single-stream normalization

On the M5, the prepared decoder now combines residual and normalization work at both boundaries of each feed-forward block. [Matched runs against the previous native path](../evals/m5-air/ffn/) raised throughput from **112.17 to 115.45 tok/s at 4K** and **92.46 to 95.30 tok/s near 32K**. The longer trials reduced p95 token gaps from 11.54 to 10.92 ms. These are cached 128-token replies, separate from the sustained run below.

### Prepared INT8 attention

The M5 now shares cache reads across four query heads from 257 through 8,191 visible positions. The 8,192+ path already did this. [Paired measurements](../evals/m5-air/attention/) on three prompt suffixes showed **1.66% higher throughput at 4,096** and **3.89% at 7,936**, with 5.50% and 7.97% lower estimated GPU energy per token. The 128 generated IDs matched in all 48 pairs. These are comparisons with the previous native dispatch, excluding prefill.

## Sustained 32K decoding

### Four-row layout

The [endurance chart](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/four-row-replays.svg) labels each session by its measured average device GPU power over the final ten minutes. The [10.07 W session](../evals/m5-air/rerun-2026-12-14/summary.json), [5.27 W nominal start](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/unpack-nominal-endurance.json) and [2.62 W warm start](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/unpack-endurance.json) all used the opt-in four-row projection. These readings describe observed power. The engine did not set wattage limits. Device state and other GPU workloads can affect the readings.

The fastest run in the original series used the opt-in four-row layout. We replayed the same cached prompt with the same binary from two starting states on AC. Each reply consumed the final prompt token and produced 128 predictions. All 998 replies reproduced the saved IDs.

The warm run used less GPU energy per token and delivered fewer tokens per second. These device-wide estimates include other GPU clients. The [power measurements](../evals/m5-air/energy/fused.md#higher-power-replay-of-the-same-build) show why a short peak alone is a poor guide to sustained speed.

## Images, audio and memory

The [media comparison](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/rerun-2026-12-14/media.jsonl) uses complete response times because the native client records the first token ID and Ollama records the first visible text. Divide the sum of Ollama wall times by the corresponding MetalEngine total. The six correct image pairs gave **1.98×** and the four spoken-image pairs gave **1.90×**. Both engines misread the printed code. All 12 pairs count toward the memory comparison, including the OCR failures. Footprint covers the MetalEngine process or the Ollama runner, excluding the Ollama parent.

The [speech and quality checks](../evals/m5-air/rerun-2026-12-14/) distinguish first playable audio from synthesis throughput. Both engines produced false descriptions for noise and music. Matching a stored waveform verifies repeatability only.

# Early M5 Air measurements

Selected tables from the original LFM3 Omni runs on the 24 GB Air. These preserve mixed results, individual workloads and failed quality checks behind the [tuning brief](../../../docs/M5-AIR-TUNING-BRIEF.md). Each section used its own build and controls. Compare within a section only. Earlier means the control from that experiment. A faster result can still give a wrong answer.

The source labels identify the old local records. The excerpts omit machine-specific links and commands. Only the [listed historical bundles](README.md) have verified source or shader reconstructions. These notes do not require those local directories.

## Lossless scale packing

The [14 original observations](scale-packing.csv) record decode speed, peak footprint and generated token digests in run order. A per-matrix 16-code window with packed nibbles, exception bitmaps and a fallback table increased peak memory on the two repeated prompts. The long prompt had just one pair. This is separate from the [zero-order entropy estimate](../second-pass/blocked/README.md#entropy-screen).

## Four requests and speech kernels

Original record `metal-engine-round4/results.md`

### Four simultaneous text requests

Each comparison used the local lfm3-omni:latest checkpoint, greedy decoding, fresh sessions, warm weights and four requests released together. The paired rows matched both the number of input tokens per prompt and actual output counts. A and B are different prompt sets with different lengths. The uneven run used A with limits of 64, 96, 128 and 160. The final three pairs ran alongside three CPU workers. Other software continued running. AC was connected with Low Power Mode off when checked. The Mac reported fair thermal state on the six paired native runs in each precision. No battery or Low Power Mode measurements in this series.

| Work | Added CPU workers | NVFP4 head | BF16 head | Ollama | Fast mode relative to Ollama |
|---|---:|---:|---:|---:|---:|
| A | 0 | 306.9 | 243.6 | 265.7 | +15.5% |
| B | 0 | 307.8 | 238.4 | 244.6 | +25.8% |
| Uneven | 0 | 230.1 | 178.7 | 200.1 | +15.0% |
| A | 3 | 248.3 | 223.1 | 220.6 | +12.5% |
| B | 3 | 232.8 | 182.9 | 206.0 | +13.0% |
| Uneven | 3 | 143.0 | 135.3 | 152.5 | −6.2% |

The highest measured native process peak across paired rows was about 1,329 MB with the optional head and 985 MB with BF16. These are process ledger peaks and exclude other processes. The paired runner did not sample equivalent Ollama memory. No comparison of memory savings follows from these numbers.

### Speech changes and rejected experiments

The original PCM sampler remains. A 16×16 work tile reduces the padded row count for 12 slots. The first four codebook predictions run in the same GPU submission as the final backbone layers. The subsequent two reveals depend on sampled codes. Random draws retain their order. Paired native control used the same texts and seeds with order reversed between banks. Across 20 clips the original yielded 3.11× real time and the new build 3.32×. Startup p50 went from 73.9 to 75.9 ms and p95 from 110.1 to 102.6 ms. Results differed by bank. Across the first ten clips generation was effectively tied. The second ten favored the new build. All 20 Float PCM files matched the prior GPU mode byte for byte. Concurrent indexing and file transfer were observed during the series. No other workloads were stopped.

The ordered GPU sampler reached 5.26×, the parallel scan reached 5.58× and changed one waveform. Both were rejected. The smaller standalone tile reached 5.58×. The first combined version reached 3.87×. The alternative text kernel showed no reliable gain. Retained all of these measurements, including the slow runs. Early shader compilation diagnostics are in narrow/compiler.log. Only successful executions contribute timing data.

### Sustained run and quality checks

The final release build processed A five times in succession in one process with weights warm, fresh sessions and no added load generator. Rates in run order were **173.0, 170.9, 168.1, 150.3 and 157.6 tok/s**. Median 168.1. All 2,560 token IDs matched the paired run for A. First-token latency increased from 151 to 255 ms. The measured thermal state was fair throughout. This later run coincided with other work on the machine. It did not have a concurrent Ollama control, and its cause cannot be assigned to one process or to thermals alone. Treat 300 as an open sustained target.

The final release mixed-length NVFP4 and set B BF16 outputs were also checked against generation one request at a time. The test suite checked grouped and serial results across three head/cache configurations, nibble/scale correctness, a vision comparison to MLX (relative L2 0.00710), and both speech CLI paths. See verification log. The grouped scheduler changes the latency distribution. Neither scheduler changes model capability. Token parity with the same precision is a regression check. It does not certify factual correctness or equal answers across precision modes.

### Alternating speech trial on the final build

Ten English inputs in two passes. Each pass excluded one additional warmup utterance. The first engine alternated by sentence, and order reversed for pass B. Both engines remained loaded. The native timer started before tokenization, with first audio measured at the first 1,440-sample Float callback. Ollama's timer started before the local request and detected the first two PCM bytes. Native output conversion and HTTP overhead are excluded. Ollama sampled its own seeds. The paired durations differ. Several unrelated background workloads were active, including a TypeScript build. No machine settings changed.

| Measure | Native GPU | Ollama |
|---|---:|---:|
| First audio p50 | 102.7 ms | 133.4 ms |
| First audio p95 | 165.1 ms | 205.9 ms |
| Aggregate audio duration / generation time | 2.776× | 2.801× |
| Median utterance speed | 2.90× | 2.82× |
| Slowest utterance | 1.49× | 1.83× |
| Observed p95 gap between chunks | 43.7 ms | 33.9 ms |
| Observed process peak | 1,260 MB | 2,739 MB |

Native returned first audio sooner in 15/20 cases and generated faster in 12/20. No native clip reached 6×. Memory observations use the process ledger peak on Metal and a post-request child-process rusage counter on Ollama. The counter scopes differ and these are high-water marks, so do not infer request-level p95 or a guaranteed percentage reduction. Chunk gaps include transport and buffering on Ollama.

The native audio matched all 20 previous seeded GPU recordings byte for byte, so their first and second transcription checks apply to these samples. That preserves the earlier 17/20 strict and 20/20 after number and clock formatting normalization. Both release-check WAVs matched their previous SHA-256 hashes. This does not measure naturalness or certify arbitrary input.

## Sentence grouping

Original record `metal-engine-round6/results.md`

The original 64-word passage at seed 413 hit its 480-frame cap again. The continuous stream matched round 5 byte for byte, repeating the final instruction. The grouped stream ended after 22.24 s under the same global budget. One reproduction selected for failure cannot estimate the probability of future loops. No new Ollama benchmark here.

| GPU passage metric | Continuous | Sentence groups |
|---|---:|---:|
| End marker before limit | 27/28 | 28/28 |
| Full normalized ASR match | 23/28 | 23/28 |
| New passage ASR matches | 12/16 | 13/16 |
| Completed audio per wall second, failed time charged | 3.821× | 4.038× |
| First playable PCM median, completed pairs | 82.8 ms | 69.8 ms |
| First playable PCM p95, completed pairs | 115.8 ms | 90.7 ms |
| Synthesized seconds per wall second, completed pairs | 4.049× | 3.974× |
| Wall seconds for 27 completed pairs | 106.428 | 108.627 |

Group delivery time changed by +2.1% (exploratory four-round bootstrap range -2.6% to +12.9% at 95%). There is no clear sustained speed improvement. For the 16 new split pairs alone, the time changed from 58.557 s to 57.261 s. Round order and system state mattered.

| Round | Pairs | Continuous wall s | Grouped wall s | Continuous audio rate | Grouped audio rate |
|---|---:|---:|---:|---:|---:|
| 1 | 6 | 16.587 | 20.043 | 5.542× | 4.494× |
| 2 | 7 | 23.887 | 23.417 | 4.772× | 4.872× |
| 3 | 7 | 32.244 | 32.476 | 3.471× | 3.528× |
| 4 | 7 | 33.71 | 32.691 | 3.356× | 3.455× |

The eight additional unsplit controls (four seeds each on one long sentence and one short read) produced identical PCM within each pair. One of them took 11.50 s grouped versus 4.03 s continuous. Across all 36 requests per arm, counting failures as no usable audio and charging all elapsed time, the rates were 3.862× continuous and 3.806× grouped. All control timings remain in the raw data.

At 32 group boundaries the sample jump was zero, estimated pauses ranged from 180 to 600 ms (median 430 ms) and at least 4.5 s of buffered audio remained. Starting playback with the first 60 ms of audio would have left a 4.47 ms shortfall once on the second block of a grouped stream, before any join. No continuous request showed a deficit. No PCM clipping. These are simulated delivery checks, not a speaker test.

### Decision

Ship as an opt-in flag on both speech commands. The default stays continuous. Add `--sentence-groups` after the optional seed to use the passage reader. The original seed and input are in the regression workflow. Both modes share the original text limit. This is mitigation for a particular class of failures. It cannot address runaway single sentences or guarantee faithful pronunciation.

## Media quality and speech detection

Original record `metal-engine-round7/results.md`

### What cleared the bar

18 warm comparisons against Ollama cleared the 1.5× first-token target and 30% memory reduction. This covers six cases, including one 1080p screenshot and two encodings of the same spoken invoice task. One of the six cases still failed on both engines. These results establish performance on this set only. A correct final answer, a low tail latency and behavior on new material each require separate checks.

| Input | Pairs | Ollama time / Metal time, pooled | Range per pair | Correct on each engine |
|---|---:|---:|---:|---:|
| Printed code, 768 | 3 | 1.95× | 1.69–2.16× | 0/3 |
| Earth photo | 3 | 1.79× | 1.67–1.94× | 3/3 |
| Shapes, 1024 | 3 | 2.11× | 1.96–2.38× | 3/3 |
| Highlighted field, 1080p | 3 | 1.91× | 1.88–1.94× | 3/3 |
| Spoken question + PNG | 3 | 1.81× | 1.79–1.81× | 3/3 |
| Spoken question + JPEG | 3 | 1.80× | 1.79–1.82× | 3/3 |

Across images, first-token totals were 29,193 vs 15,465 ms (1.89×). Across spoken questions plus images, 21,047 vs 11,666 ms (1.80×). The smallest paired reduction in the process physical footprint peak was 47.1%. The smallest reduction in each request’s sampled 95th percentile of live physical footprint was 48.6%. The largest process peaks were 4,689 vs 2,378 MB. The sampler targeted 10 ms intervals. Peak includes warm-up. These are runner process measurements, not total system memory or the 95th percentile of peaks across requests.

### Correctness

Both engines got 15/18 answers right. For 7352 the default Metal path gave 4567 every time and Ollama gave 7569. An independent Apple Vision reader now accepts a cropped number only on agreement of two recognition passes. It read 32/33 correctly including 7352, abstained once on 0000 in Georgia, and rejected all 12 blank or mixed-character controls. This tool is opt-in and does not improve general visual reasoning. OCR cases

### Concurrent text

Both arms use the same output head within each comparison and FP32 full-attention cache. Warm weights, fresh sessions, tokenization through last token ID. Fixed limits of 128 each or 64/96/128/160 for uneven lengths. Rate is total generated tokens divided by total elapsed wall seconds per arm. Output IDs matched between arms in each case. Comparisons here are against the previous native engine. The optional NVFP4 head can change answers relative to BF16. Timing varies widely, and reversing order helps reveal this. No new Ollama concurrency comparison.

| Output head | Active requests | Pairs | Before tok/s | After tok/s | Change | Last request to get first token, median ms before → after |
|---|---|---:|---:|---:|---:|---:|
| BF16 | Two | 2 | 96.2 | 110.3 | +14.7% | 86.5 → 89.6 |
| BF16 | Three | 2 | 140.7 | 162.6 | +15.6% | 121.6 → 112.4 |
| BF16 | Four uneven | 2 | 149.3 | 159.5 | +6.8% | 137.7 → 142.1 |
| BF16 | Four equal | 2 | 197.3 | 196.2 | -0.6% | 135.1 → 137.7 |
| NVFP4 | Two | 2 | 100.8 | 148.4 | +47.3% | 95.5 → 84.9 |
| NVFP4 | Three | 2 | 126.9 | 161.9 | +27.6% | 124.6 → 113.3 |
| NVFP4 | Four uneven | 2 | 153.9 | 167.5 | +8.9% | 143.1 → 146.0 |
| NVFP4 | Four equal | 6 | 191.3 | 195.4 | +2.1% | 169.7 → 169.9 |

Two and three requests improved in both orders for both heads. Four equal-length NVFP4 requests fell 4.1% in the first two pairs and rose 5.0% in the next four. Treat that as inconclusive. The BF16 four-way result is essentially flat. The release runs did not reach 415.1 tok/s. The 32K code task generated the right release tag OAK-2841 but named the package tokenize instead of Meridian. The wrong opening is a real error even with a 128-token output limit.

## Short-context batches

Original record `metal-engine-round8/results.md`

The new short-context path groups four independent requests for query and key rotation, KV writes and attention. Each layer goes from four sets of four GPU dispatches to two dispatches for those operations. Projection math and model weights are unchanged. Eligibility requires 128-wide heads, four active sessions, each below position 255 and each using unwrapped, uncompressed storage for that layer. The original path handles all other cases. See the implementation, shaders and checks.

### Fresh matched pairs

Two reversed orders per row, fresh processes with warm weights. Each pair used four simultaneous inputs and the same number of prompt and generated tokens per request. Equal lengths are 128 tokens per request. Uneven limits are 64, 96, 128 and 160. The engine uses grouped short-prompt admission. Rates are summed output tokens divided by summed elapsed seconds. Ollama 0.40.19 ran locally with four parallel slots. The NVFP4 head is optional and approximates the tied output weights. This is a different tradeoff from the default BF16 head.

| Work | Earlier Metal | New Metal | Ollama | New vs Ollama | Median last stream starts, new vs Ollama |
|---|---:|---:|---:|---:|---:|
| Equal · BF16 | 236.9 | 252.8 | 260.7 | 0.97× | 120 vs 265 ms |
| Equal · NVFP4 | 302.7 | 327.5 | 259.3 | 1.26× | 117 vs 233 ms |
| Uneven · NVFP4 | 249.0 | 253.3 | 196.7 | 1.29× | 117 vs 234 ms |

Small sample. Native timing includes prompt encoding through final token IDs. Ollama includes local HTTP and string delivery. Native first-token timing ends at ID availability and Ollama at first nonempty content. These differences favor native. Generated IDs match the earlier native engine within each precision. Matching output lengths with Ollama do not establish equivalent answers. The minimum observed reduction in runner process peak was 51.6% and in sampled p95 live footprint 50.3% across these six pairs. The sampler targeted 15 ms intervals and began after warm-up. Peak is the process lifetime high-water mark. Sampling can miss excursions. Ollama measurements cover the runner only. Process ledger accounting includes mapped weights differently from private allocations, so these numbers cannot establish total physical RAM savings.

### Repeated bursts

Two blocks per head, each arm serves four consecutive bursts per process. The first block starts with the old binary, the second starts with the release. Fresh sessions on each burst, same four prompts. Peak is the largest process footprint across the bursts. p95 is pooled over all within-stream inter-token gaps. This checks a warmed closed workload, without mixed arrivals or sustained Ollama control.

| Output head | Arm | Bursts | Total tok/s | Last stream starts, median ms | p95 gap ms | Max peak MB |
|---|---|---:|---:|---:|---:|---:|
| BF16 | base | 8 | 216.8 | 128.0 | 20.86 | 984.5 |
| BF16 | release | 8 | 231.5 | 132.6 | 17.39 | 984.8 |
| NVFP4 | base | 8 | 260.9 | 121.9 | 17.97 | 1328.9 |
| NVFP4 | release | 8 | 280.6 | 124.0 | 19.75 | 1329.1 |

### Long-context regression check

The incident and fiction cases still passed. Code review still failed. Three replays per prompt measure repeatability, not generalization. The 100 tok/s long-context and 120 tok/s sustained single-user targets remain open.

## Partial batches

Original record `metal-engine-round16/decision.md`

### Decision

Keep the existing engine default. No OpenCode or model changes. The longer-context experiment missed on four 384-token requests. The reduced patch for two or three sessions helped the 64/96/128/160 workload in both precisions. It did not improve every width. In particular, the alternate two-request set lost 5.8% in pooled throughput. With three BF16 requests the alternate set improved in all six pairs while the earlier repeated set lost throughput and its p95 token gap doubled. Splitting phases in that earlier set shows a smaller mean GPU interval (14.05 to 13.67 ms) but a larger mean wall interval outside GPU timestamps (0.66 to 3.44 ms). These measurements cannot identify the cause of the stalls. Four full rows follow the same GPU path in the reduced candidate. The variation even there limits inference.

All 92 timed bursts matched the baseline token IDs within their comparisons. See paired changes and cancellation and refill. The transition check forced fixed-length decode through row changes, including a 235-token starting prefix. Both builds emitted identical sequences on both output heads with FP32, FP16 and INT8 full-attention caches. Correctness here means agreement with the current engine, not factual accuracy.

The target is 415.1 tok/s with comparable latency. No new Ollama measurement in this pass. Absolute rates varied during sustained testing. The original Ollama comparison used a different run. A change to simultaneous four-row throughput must target work that happens every step while all four rows are active, such as packed projections or vocabulary projection. Profile those separately before changing precision.

## Shared media work

Original record `metal-engine-round17/results.md`

Kept one change in LFM3GPU.swift. On Apple GPU family 10, two or four SIMD groups now share each unpacked 32×64 NVFP4 weight tile for complete groups of 128 or 256 padded prompt rows. The groups compute distinct 64-row products in the original K order. The other shapes still use one SIMD group. Model, output head, KV policy, checkpoint, answers and prompt processing are unchanged. This targets prompt processing, including the text part of multimodal requests. Single-token generation uses a different kernel.

### Paired native comparisons

12 pairs, fresh processes with warmed weights in opposite orders, six previously used inputs, Mac on AC, thermal state 1 throughout. Summed first-token time fell 6.6% (1.071×). All 12 pairs got faster and every generated ID matched. Maximum peak 2,377 → 2,382 MB, maximum sampled p95 2,372 → 2,378 MB. The small increase is included. The memory advantage relative to Ollama already existed.

### Local Ollama 0.40.19 comparison

Both orders per input, two fresh processes per engine per input with separate warm-up, equal prompt counts, 4096 context, greedy generation, default BF16 head and FP32 KV in Metal. Times below are mean milliseconds to first token. Speed is the ratio of summed times. The thermal state was 1 throughout. Both versions use the same local checkpoint. The Metal clock runs from supplied media bytes and template IDs through preprocessing to first ID. Ollama runs from a local chat request to its first nonempty content fragment. The latter includes HTTP, serialization and text delivery, favoring Metal. As a sensitivity check, wall time through receipt of the full response also improved. The comparison measures these interfaces, without a claim about identical internal computation.

| Input | Old Metal A/B | Shared A/B | Ollama confirm | Shared confirm | Ratio | Answer |
|---|---:|---:|---:|---:|---:|---|
| Shapes 1024 | 736 | 681 | 1734 | 772 | 2.24× | Two, blue |
| Highlighted row 1080p | 1752 | 1618 | 3779 | 1998 | 1.89× | VA-5187 |
| Globe | 2027 | 1912 | 4028 | 2109 | 1.91× | Africa |
| Spoken invoice PNG | 1782 | 1687 | 3826 | 2238 | 1.71× | $324.00 |
| Spoken invoice JPEG | 1798 | 1666 | 3796 | 2068 | 1.84× | $324.00 |
| OCR | 375 | 348 | 1039 | 405 | excluded | Expected 7352. Metal 4567. Ollama 7569. |

A/B and confirm were separate runs under different sustained loads. Compare within a pair. The five correct cases gave 1.955× on images and 1.770× on mixed inputs, with individual minima 1.872× and 1.538× respectively. Whole-request external time ratios were 1.916× and 1.753×. The two invoices reuse one document and question. These are development examples. The speed target held on them, with no guarantee across image sizes, prompts or thermals. Neither engine passed OCR. The original 246 ms and 510 ms absolute anchors were for other inputs.

Across all 12 confirmation pairs, runner physical peak was at least 47.2% lower and per-request sampled p95 footprint at least 48.4% lower. Largest Metal peak 2,381 MB vs Ollama 4,677 MB, largest Metal p95 2,376 MB. Physical process high-water includes warm-up. Live p95 is within each request from roughly 10 ms samples. Samples miss brief spikes. Memory-mapped weights may be accounted differently. Only the Ollama runner is counted. No claim of total system RAM savings.

### Validation and reuse

The release suite passed all packed scale and nibble checks at widths 2–4, serial/batch parity for three head/cache combinations, vision parity against the MLX reference (relative L2 0.0071), and the speech format, amplitude and duration probes. In the separate speech trial, 11 of 12 warmed baseline requests reached the first PCM packet within 71 ms. The slowest took 75.37 ms. The cold GPU CLI checks took 155–173 ms to first PCM. These are distinct conditions. The opt-in TensorOps speech path keeps its 16-column kernel. The library initializer still defaults to the reference depth path.

### Sustained load

Each prompt reached 32,768 tokens with 128 generated tokens. The prefix was prepared once per input, then the cache was restored for three replies. Rates exclude the first token and prompt preparation. These are NVFP4 output head runs with INT8 full-attention KV. No long-context Ollama rerun in this round.

| Input | Early control tok/s | Retained tok/s | Late control tok/s | Quality |
|---|---:|---:|---:|---|
| Incident handoff | 83.29 | 68.43 | 63.46 | Pass |
| Code review | 85.57 | 68.28 | 57.45 | Wrong package |
| Fiction analysis | 90.13 | 62.69 | 53.51 | Pass |

All nine streams matched the initial control token for token. The candidate runs came between the two controls. Load and thermal state varied, including other desktop activity. No causal decode improvement can be inferred. The measured range misses 100 tok/s. This patch runs only during multi-token prompt processing. It does not change the single-token decode kernel.

The first sustained four-request check gave 143–146 aggregate tok/s with the BF16 output head and 164–190 with the optional head. Two runs on each of two prompt sets, four 128-token answers each, full width after the initial admission. Those results are well below the earlier short trial. The separate reverse-order comparison repeats the original prompts per precision across both builds.

## 32K replay and cache packing

Original record `metal-engine-round19/results.md`

63.27 tok/s over 900.6 seconds. Last ten minutes averaged 62.92 tok/s. The 80 and 100 tok/s sustained goals and maximum 4% slowdown remain open. All 445 of 445 timed replies matched the earlier Metal replay exactly. 56,960 generated tokens represent repeated stability checks on **one question**. Both engines previously included an unsupported story attribution that the fixture scorer misses.

| 32K replay | Current | Earlier Metal | Earlier Ollama |
| --- | ---: | ---: | ---: |
| All 15 minutes, tok/s | 63.27 | 60.56 | 54.18 |
| Including resets, tok/s | 63.25 | 60.53 | 52.74 |
| First minute, tok/s | 80.08 | 89.31 | 67.29 |
| Last minute, tok/s | 61.79 | 62.96 | 55.63 |
| Slowdown, % | 22.84 | 29.51 | 17.32 |
| First three minutes, tok/s | 65.45 | 70.41 | 60.16 |
| Last three minutes, tok/s | 62.84 | 62.64 | 55.92 |
| Median gap, ms | 15.39 | 16.21 | 17.73 |
| p95 gap, ms | 19.83 | 20.08 | 22.39 |
| p99 gap, ms | 23.60 | 32.67 | 37.38 |
| Time in GPU command buffers, % | 96.59 | 94.52 | — |

Throughput counts 127 gaps divided by first-to-last time per 128 generated tokens, pooled over completed requests. Each starts from a cached 32,639-token prefix and processes the final input token before generating. Resets, the last input and first output are included in wall throughput. The measurement excludes prefill and warm-up. Minute windows assign each reply to its start time. The earlier runs are historical comparisons on the same laptop, with different background activity. Only the paired test below directly alternates code versions. The current run also sampled device counters once per second. The estimates are system-wide and align to within about a second.

| Minute | Current tok/s | Prior Metal | Prior Ollama | Current GPU median, ms | Dominant GPU state | GPU W |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 80.08 | 89.31 | 67.29 | 11.57 | P11 | 9.28 |
| 2 | 55.19 | 69.74 | 62.04 | 16.78 | P4 | 3.59 |
| 3 | 60.85 | 51.89 | 50.94 | 15.05 | P5 | 4.09 |
| 4 | 65.54 | 58.00 | 43.26 | 14.22 | P5 | 4.47 |
| 5 | 57.91 | 56.74 | 53.93 | 16.23 | P5 | 4.25 |
| 6 | 58.54 | 52.93 | 54.88 | 16.09 | P5 | 3.94 |
| 7 | 57.95 | 51.81 | 51.78 | 15.38 | P5 | 3.82 |
| 8 | 60.56 | 52.08 | 49.81 | 14.85 | P5 | 4.01 |
| 9 | 66.96 | 60.03 | 54.68 | 14.31 | P5 | 4.59 |
| 10 | 66.37 | 61.81 | 55.29 | 14.39 | P5 | 4.55 |
| 11 | 65.31 | 57.99 | 45.59 | 14.64 | P5 | 4.42 |
| 12 | 64.98 | 57.92 | 55.35 | 14.76 | P5 | 4.42 |
| 13 | 63.36 | 61.94 | 57.33 | 15.00 | P5 | 4.25 |
| 14 | 63.37 | 63.03 | 54.81 | 15.11 | P5 | 4.23 |
| 15 | 61.79 | 62.96 | 55.63 | 15.27 | P5 | 4.04 |

At the current 15.81 ms per decoded interval, 80 tok/s would require a 20.9% reduction to 12.50 ms. Removing all time outside the measured GPU interval would give 65.5 tok/s if the measured GPU time stayed constant. That thought experiment is for this run only.

### What changed

The engine keeps the same model, 32,768-token limit, INT8 full attention cache, four half-precision scales per head vector and NVFP4 output head as the previous endurance test. The patch is relative to the existing working tree when this test started. Source digests identify the tested version.

Attention sweep and rotating order weight test show why these candidates were selected. Median GPU time on 32,768-key grouped attention changed from 308.87 to 278.28 microseconds. At 8,193 keys it was 86.22 vs 86.78. The 128,000-row final projection took 1.950 vs 1.757 ms. The 7,680-row gated projection stayed near 0.135 ms. These kernel timings cannot be summed to predict request time. Summary.

Earlier runs are kept separate. Pilot, constant pointer experiment, interrupted cache-only validation with 51 matched pairs and an unmatched arm excluded, seven new unpack options plus control, unpack-only comparison with new first. None of these are pooled with the final comparison.

### Combined test

32 complete pairs, alternating AB and BA, with one excluded warm-up per build. The two processes held their prefixes and took turns generating the next 128 tokens. Every answer matched the old build exactly. Scoring reports the second arm (combined) relative to the first (original). Token gap tails pool all 4,064 gaps per build. The p95 line in combined.txt averages per-reply p95s, a different statistic.

| Measure | Original | Combined |
|---|---:|---:|
| Pooled decode tok/s | 48.76 | 48.64 |
| Median token gap, ms | 18.88 | 18.67 |
| Pooled p95 gap, ms | 31.58 | 31.08 |
| Pooled p99 gap, ms | 56.28 | 75.73 |
| Gaps above 50 ms | 48 | 82 |
| Device GPU mJ per output token | 65.14 | 60.28 |
| Device DRAM mJ per output token | 50.04 | 50.58 |

Observed GPU energy fell 7.47%. The 95% block bootstrap range was −9.73% to −5.07% for GPU energy and −6.56% to +7.18% for time per decoded token. P99 got worse in this sample, with a wide interval for the difference (−17.95 to +48.81 ms). No reliable overall speed or tail improvement. GPU and DRAM counters measure the whole device over a burst and include other work. They do not measure process energy or total battery power. Repeated ABBA blocks on one busy Mac are not independent replications.

## One speculative guess

Original record `metal-engine-round20/results.md`

LFM3 Omni, local Ollama weights, NVFP4 output head and INT8 full cache throughout. No default engine changes. The most promising experiment is prompt lookup for greedy decoding. Its benefit depends on how much of the answer repeats the input or earlier output. We did not lower precision or train another model.

### Paired endurance on the original fiction workload

| 15-minute paired test | Serial | One guess |
| --- | ---: | ---: |
| Replies | 210 | 210 |
| Decode tok/s | 55.57 | 64.58 |
| Tok/s including state restore and index | 55.50 | 64.37 |
| Final ten minutes, tok/s | 53.60 | 62.60 |
| First-to-last minute drop, % | 37.29 | 40.41 |
| P50 token gap, ms | 17.59 | 17.96 |
| P95 token gap, ms | 23.56 | 28.00 |
| P99 token gap, ms | 33.49 | 38.62 |
| Gaps over 50 ms | 48 | 114 |
| GPU ms/output token | 17.01 | 14.76 |
| GPU mJ/output token | 68.37 | 60.03 |
| DRAM mJ/output token | 50.19 | 41.04 |

The predeclared comparison alternated methods in one process for 904.96 seconds total. Each block has two pairs ordered lookup/serial then serial/lookup. All 420 timed replies returned all 128 reference IDs from round 18. This is the strongest of the development prompts for lookup and the original endurance workload. It is a stability check on one answer, not general quality validation. The earlier unsupported attribution is unchanged.

The observed change in decode rate was +16.22% (95% interval +14.23% to +18.25%), inclusive throughput +15.98% (95% interval +14.01% to +17.99%), and whole-device GPU energy per output token -12.20% (95% interval -12.82% to -11.57%). Percentile intervals resample 5,000 sets of complete four-reply blocks with seed 42. These describe run variation on a shared machine. Time correlation and shared device activity limit interpretation. No process-level energy or memory claim. One allocation for the combined model makes process high-water comparisons inappropriate.

| Minute | Serial tok/s | One guess tok/s |
| --- | ---: | ---: |
| 1 | 81.74 | 99.87 |
| 2 | 63.39 | 75.12 |
| 3 | 48.53 | 52.88 |
| 4 | 50.79 | 55.06 |
| 5 | 52.33 | 61.76 |
| 6 | 58.58 | 68.59 |
| 7 | 55.03 | 66.81 |
| 8 | 56.53 | 66.42 |
| 9 | 56.99 | 64.72 |
| 10 | 52.27 | 65.47 |
| 11 | 54.49 | 59.18 |
| 12 | 45.16 | 53.64 |
| 13 | 52.49 | 61.04 |
| 14 | 53.91 | 61.45 |
| 15 | 51.26 | 59.51 |

### Workload sensitivity

| Workload | Draft limit | Serial tok/s | Lookup tok/s | Rate change | Serial p95 ms | Lookup p95 ms | Attempts | Extra tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| incident-handoff | 1 | 89.18 | 98.32 | +10.3% | 12.41 | 13.11 | 17 | 14 |
| incident-handoff | 2 | 63.77 | 65.31 | +2.4% | 18.48 | 25.69 | 14 | 17 |
| code-review | 1 | 88.84 | 85.67 | -3.6% | 12.31 | 14.61 | 13 | 4 |
| code-review | 2 | 60.53 | 60.04 | -0.8% | 20.96 | 24.99 | 12 | 5 |
| fiction-analysis | 1 | 77.91 | 96.33 | +23.6% | 16.12 | 16.65 | 36 | 30 |
| fiction-analysis | 2 | 60.30 | 72.27 | +19.9% | 23.18 | 26.80 | 28 | 38 |

All outputs agreed within and across both development sweeps. Seven further checks for the two-guess variant covered four archive questions and three shorter inputs crossing the 1,024-position ring boundary. Separate forced rejection tests used the serial answer solely to construct controlled right and wrong guesses, never for timing. They matched all 96 IDs on each ring case, with 32 acceptances and 32 rejections per case for the one-guess check, plus rejection at either proposal position in the two-guess check.

### GPU kernel experiments

Device probe exposed timestamps only. Xcode command-line tools were present but xctrace was unavailable. No occupancy measurements were made. Single-token weight dequantization already happens directly in the shader. Grid sweep measured 80 launch configurations across six projection shapes, 16 trials each in rotating/reversed order. Every output buffer matched the reference bitwise. The strongest median group shape on the large head and FFN projections improved less than 1% in this sweep. Raw times.

A fused normalization kernel combined the post-operator RMS, residual addition and FFN input normalization, eliminating one dispatch per layer. The initial shader failed to compile due to duplicate variable declarations. After correction 16 pairs measured 59.07 to 59.92 tok/s. The time-per-token bootstrap interval crossed zero. Scoring. No promotion.

## Adaptive speculation

Original record `metal-engine-round21/results.md`

The policy reduced wrong verifications in the known code review but did not consistently beat fixed lookup on fresh inputs. Both methods were most effective on copied passages. On incident handoff, dispatch copy and course change the adaptive and fixed paths submitted the same guesses. Timing differences on those rows are weak evidence of any algorithmic improvement. Keep the prototype experimental.

### 32K development replays
These are known workloads, run in 12 counterbalanced triples apiece. Rates are pooled output tokens per second, including prompt indexing and generation. Intervals in brackets are descriptive 95% bootstrap intervals on the percentage change.

| Workload | Serial | Fixed | Adaptive | Adaptive vs serial | Adaptive vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| incident-handoff | 85.72 | 94.96 | 94.84 | +10.6% [+7.5, +13.9] | -0.1% [-2.2, +1.8] |
| code-review | 38.94 | 39.38 | 41.99 | +7.8% [+2.4, +13.9] | +6.6% [+3.4, +9.8] |
| fiction-analysis | 51.80 | 61.98 | 62.88 | +21.4% [+15.7, +28.2] | +1.5% [-3.9, +7.7] |
| pooled | 52.96 | 57.63 | 59.69 | +12.7% [+9.5, +16.2] | +3.6% [+1.3, +6.1] |

| Workload | Fixed hit/tries | Adaptive hit/tries | Skipped (correct) | Resumed | Serial p95 | Fixed p95 | Adaptive p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| incident-handoff | 14/17 | 14/17 | 0 (0) | 0 | 13.40 | 14.79 | 14.92 |
| code-review | 4/13 | 2/5 | 10 (3) | 1 | 34.78 | 35.34 | 31.39 |
| fiction-analysis | 30/36 | 29/35 | 2 (2) | 2 | 22.36 | 26.66 | 24.71 |

### New synthetic probes
These prompts were created after the decision rule was set. Six counterbalanced triples per prompt. These are synthetic performance checks, not blind measures of answer quality. They use different input lengths, so their absolute throughput does not measure 32K endurance.

| Workload | Serial | Fixed | Adaptive | Adaptive vs serial | Adaptive vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| dispatch-copy | 57.96 | 81.29 | 84.45 | +45.7% [+33.3, +59.3] | +3.9% [-11.6, +22.3] |
| new-explanation | 61.41 | 63.93 | 61.99 | +0.9% [-12.0, +16.6] | -3.0% [-11.9, +5.3] |
| patch-review | 55.02 | 57.65 | 55.62 | +1.1% [-9.9, +13.9] | -3.5% [-15.0, +10.0] |
| course-change | 61.45 | 67.92 | 68.01 | +10.7% [+5.1, +15.7] | +0.1% [-7.8, +7.8] |
| pooled | 58.84 | 66.65 | 65.95 | +12.1% [+6.3, +18.2] | -1.1% [-6.8, +5.0] |

| Workload | Fixed hit/tries | Adaptive hit/tries | Skipped (correct) | Resumed | Serial p95 | Fixed p95 | Adaptive p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dispatch-copy | 56/67 | 56/67 | 0 (0) | 0 | 20.44 | 27.14 | 25.95 |
| new-explanation | 3/5 | 1/5 | 2 (2) | 2 | 24.82 | 19.72 | 24.24 |
| patch-review | 1/6 | 0/1 | 6 (1) | 0 | 24.75 | 25.25 | 26.51 |
| course-change | 23/27 | 23/27 | 0 (0) | 0 | 17.97 | 21.09 | 25.14 |

### Code review replication

| Workload | Serial | Fixed | Adaptive | Adaptive vs serial | Adaptive vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-review | 52.87 | 51.67 | 51.57 | -2.5% [-7.5, +3.1] | -0.2% [-6.1, +5.5] |

| Workload | Fixed hit/tries | Adaptive hit/tries | Skipped (correct) | Resumed | Serial p95 | Fixed p95 | Adaptive p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code-review | 4/13 | 2/5 | 10 (3) | 1 | 22.67 | 25.25 | 25.06 |

Only two extra IDs per reply were accepted on this workload. If each call cost exactly the same, reducing 128 calls to 126 would improve throughput by only 1.59%. The first pass spent 25.68 ms on an ordinary serial token versus 23.82 ms for the same kind of step within adaptive runs. This difference alone is enough to distort the small potential gain. The small call reduction does not explain the full initial 7.8% improvement. On repetition the adaptive method ran 2.5% slower than serial. Its interval includes zero, so this experiment does not establish a reliable speedup or a reliable regression.

## Skipping decoder layers

Original record `metal-engine-round22/results.md`

This is a one-draft-token experiment with the installed LFM3 Omni weights. There is no second model. The default engine is unchanged. Accuracy here measures agreement with the current greedy decoder, not the truth of its answers. The 100 timed replies (12,800 IDs) agreed with the round 21 serial answers. There were four distinct prompts.

### 32K confirmation

| Workload | Layers | Accepted | Break-even | tok/s | vs serial | p95 gap | GPU ms/token |
|---|---|---:|---:|---:|---:|---:|---:|
| 32K code review | serial | — | — | 65.45 | — | 19.48 ms | 14.76 |
| 32K code review | 22+0 | 50/77 (64.9%) | 106.1% | 52.46 | -19.8% | 38.58 ms | 18.66 |
| 32K code review | 23+0 | 55/73 (75.3%) | 100.6% | 57.20 | -12.6% | 37.71 ms | 17.10 |
| 32K fiction | serial | — | — | 80.86 | — | 15.12 ms | 11.87 |
| 32K fiction | 22+0 | 49/78 (62.8%) | 90.7% | 69.12 | -14.5% | 27.81 ms | 14.08 |
| 32K fiction | 23+0 | 56/71 (78.9%) | 89.3% | 76.45 | -5.4% | 25.71 ms | 12.73 |

### Development runs

| Workload | Layers | Accepted | Break-even | tok/s | vs serial | p95 gap | GPU ms/token |
|---|---|---:|---:|---:|---:|---:|---:|
| Explanation | serial | — | — | 68.81 | — | 20.11 ms | 13.91 |
| Explanation | 8+4 | 29/98 (29.6%) | 65.5% | 53.96 | -21.6% | 36.16 ms | 17.88 |
| Explanation | 12+4 | 32/95 (33.7%) | 76.4% | 52.26 | -24.1% | 37.05 ms | 18.48 |
| Explanation | 22+0 | 48/80 (60.0%) | 92.0% | 57.34 | -16.7% | 41.73 ms | 16.89 |
| Patch review | serial | — | — | 52.65 | — | 30.67 ms | 18.30 |
| Patch review | 8+4 | 18/109 (16.5%) | 67.0% | 36.81 | -30.1% | 41.36 ms | 26.26 |
| Patch review | 12+4 | 32/95 (33.7%) | 77.1% | 39.82 | -24.4% | 47.36 ms | 24.34 |
| Patch review | 22+0 | 52/75 (69.3%) | 83.7% | 48.57 | -7.8% | 44.46 ms | 20.00 |

Layers indicates the number of leading blocks plus any final blocks after skipping the middle. For example, 8+4 uses layers 1–8 and 21–24 for the guess. 23+0 exits just before the last layer. The 24-layer model verifies both input positions. The initial screening profile compares 21 configurations against the full model at all 256 positions on the development prompts. The acceptance estimate advances two positions on a match. The profile splits command buffers for stage timings. Only the separate timing runs above use the actual paired verifier. 22+0 was the fastest speculative option pooled over both development cases. The fourth configuration, 23+0, tests whether a still later exit pays off.

### What the time buys

A serial step yields one token. A self-draft attempt yields one token plus a bonus when the draft matches. With mean attempt duration D and serial step time S, break-even acceptance is D/S − 1. This is an estimate from the measured runs, assuming any unpaired final token costs S. A threshold over 100% means that even accepting every guess would be insufficient at the observed cost. The first token's prefix is computed once. The controller retains it, applies LFM3's own final normalization and head to the draft state, embeds the guess directly on the GPU, and runs the second prefix. It then evaluates the remaining layers for both positions together. The first verified token always wins. On a mismatch, it restores the convolution history from a 638,976-byte snapshot and rewinds the cursor so that stale KV rows are overwritten. For skipped-layer proposals, draft-only convolution updates are restored before verification.

All variants use the same INT8 full-attention KV, NVFP4 output head, blocked tokens, precision, 32K capacity, cached prefix split and 128-token cap. A single model served one active sequence at a time. Durations cover the full generation loop including rejection recovery but exclude prefill, the shared test reset and logging. The p95 uses all observed inter-output gaps, including bursts. For each prompt, one warm pass per mode was excluded. Rotating and reversing order places each mode twice in each position. All timed samples and stalls were retained. Statistics include descriptive 95% bootstrap intervals for percent throughput change by resampling paired rounds. A few repeated prompts on a shared laptop do not establish a universal ceiling, long-run performance, process memory savings or a new comparison with Ollama. The shared process peak cannot isolate individual variants.

## Command preparation and fusion

Original record `metal-engine-round23/results.md`

### Integrated path · 32K confirmation

8 timed rounds per input, plus one excluded warmup per arm. Thermal states [0]. Process physical high-water mark across arms 1788.8 MB.

| Workload | Mode | tok/s | Change | Paired 95% range | Wins | p95 gap | GPU ms/token | Other ms/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Incident handoff | Serial | 92.38 | — | — | — | 11.52 ms | 10.368 | 0.457 |
| Incident handoff | Prepared + fused | 94.92 | +2.75% | +2.22 to +3.36% | 8/8 | 10.99 ms | 10.239 | 0.296 |
| Code review | Serial | 89.95 | — | — | — | 12.22 ms | 10.645 | 0.472 |
| Code review | Prepared + fused | 91.60 | +1.84% | -0.38 to +4.06% | 5/8 | 11.84 ms | 10.626 | 0.291 |
| Fiction analysis | Serial | 90.99 | — | — | — | 11.85 ms | 10.525 | 0.465 |
| Fiction analysis | Prepared + fused | 93.08 | +2.30% | +1.76 to +2.78% | 8/8 | 11.50 ms | 10.447 | 0.296 |

### Command preparation and kernel fusion

8 timed rounds per input, plus one excluded warmup per arm. Thermal states [0]. Process physical high-water mark across arms 1775.1 MB.

| Workload | Mode | tok/s | Change | Paired 95% range | Wins | p95 gap | GPU ms/token | Other ms/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Code review | Serial | 89.10 | — | — | — | 12.35 ms | 10.608 | 0.615 |
| Code review | Prepare ahead | 91.67 | +2.88% | +0.90 to +4.15% | 6/8 | 11.67 ms | 10.607 | 0.302 |
| Code review | Prepared + fused | 92.79 | +4.14% | +2.82 to +5.47% | 8/8 | 11.62 ms | 10.485 | 0.291 |
| Fiction analysis | Serial | 88.67 | — | — | — | 12.49 ms | 10.626 | 0.652 |
| Fiction analysis | Prepare ahead | 90.12 | +1.63% | -1.83 to +5.18% | 5/8 | 12.22 ms | 10.780 | 0.317 |
| Fiction analysis | Prepared + fused | 90.82 | +2.43% | +0.38 to +4.79% | 6/8 | 11.91 ms | 10.690 | 0.321 |

### Separate 32K confirmation

16 timed rounds per input, plus one excluded warmup per arm. Thermal states [0]. Process physical high-water mark across arms 1790.1 MB.

| Workload | Mode | tok/s | Change | Paired 95% range | Wins | p95 gap | GPU ms/token | Other ms/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Incident handoff | Serial | 90.35 | — | — | — | 11.86 ms | 10.595 | 0.473 |
| Incident handoff | Prepared + fused | 92.74 | +2.66% | +1.70 to +3.64% | 15/16 | 11.38 ms | 10.500 | 0.282 |

### Earlier fusion-only trial

10 timed rounds per input, plus one excluded warmup per arm. Thermal states [0]. Process physical high-water mark across arms 1762.9 MB.

| Workload | Mode | tok/s | Change | Paired 95% range | Wins | p95 gap | GPU ms/token | Other ms/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Code review | Serial | 91.25 | — | — | — | 11.75 ms | 10.415 | 0.545 |
| Code review | Fused kernels | 92.07 | +0.91% | -0.50 to +2.05% | 9/10 | 11.53 ms | 10.253 | 0.608 |
| Fiction analysis | Serial | 91.12 | — | — | — | 11.48 ms | 10.527 | 0.447 |
| Fiction analysis | Fused kernels | 91.43 | +0.33% | -0.96 to +1.65% | 6/10 | 11.68 ms | 10.508 | 0.430 |

### Fusion pilot at 10.9K

2 timed rounds per input, plus one excluded warmup per arm. Thermal states [0]. Process physical high-water mark across arms 1683.2 MB.

| Workload | Mode | tok/s | Change | Paired 95% range | Wins | p95 gap | GPU ms/token | Other ms/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Patch review | Serial | 98.37 | — | — | — | 11.33 ms | 9.672 | 0.494 |
| Patch review | Fused kernels | 100.88 | +2.55% | — | 1/2 | 11.16 ms | 9.433 | 0.480 |

### Preparation pilot at 10.9K

3 timed rounds per input, plus one excluded warmup per arm. Thermal states [0]. Process physical high-water mark across arms 1683.0 MB.

| Workload | Mode | tok/s | Change | Paired 95% range | Wins | p95 gap | GPU ms/token | Other ms/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Patch review | Serial | 100.37 | — | — | — | 11.24 ms | 9.369 | 0.594 |
| Patch review | Prepare ahead | 103.19 | +2.81% | — | 3/3 | 10.53 ms | 9.406 | 0.285 |
| Patch review | Prepared + fused | 104.01 | +3.63% | — | 3/3 | 10.26 ms | 9.331 | 0.283 |

### Interpretation and limits

All 181 timed replies matched their saved greedy token sequences from round 21, totaling 23,168 generated IDs across four distinct prompts. Agreement does not establish factual accuracy. Each 32K run reuses 32,639 prefix positions and restores the mutable state before timing 128 individual steps to position 32,767. The 32K comparison excludes prefill and reset. Rate divides total tokens by summed wall time. The p95 is the nearest rank across 127 inter-token gaps per reply. GPU time comes from completed command buffers. Other time is the residual wall time, including waits.

Serial and alternatives alternate order, reversing each adjacent round. For three arms the starting order rotates between two-round blocks. The 95% ranges resample whole adjacent blocks 5,000 times within a workload. Only four order blocks were available per input in the three-way comparison. These short replays on one Mac cannot establish sustained throughput. Temperature, other activity and clock changes remain relevant. No fresh Ollama timing or independent per-arm memory estimate.

The model has 824,776,704 packed body projection bytes and 147,456,000 packed head bytes, counting scales. At 32,768 tokens the logical K/V spans another 213,909,504 full and 5,242,880 sliding bytes. Reading this payload once per token at 100 tok/s would require 119.14 GB/s before overhead. Actual DRAM traffic depends on cache reuse, repeated reads and writes. This estimate is neither a bandwidth counter nor a hard limit.

### Isolated screens and state checks

Weight unpack used actual packed weights with synthetic activations. Attention used seeded Q/K/V. Each screen has five variants and the production implementation, two excluded warmups and 24 measured blocks per shape. Every measured output matched byte-for-byte. Summary gives shape, variant, timed blocks, median microseconds, median paired percent time difference and faster blocks. Neither screen justified replacing the production implementation.

## Audio on CPU and GPU

Original record `metal-engine-audio-tensorops/results.md`

Both arms ran the same LFM3 Omni checkpoint, media bytes, greedy request templates and 4096-token capacity on AC. Model residency was warm for reported latency. The test timed in-memory WAV decode and resampling, frontend, audio/visual encoding, a fresh session's decoder prefill and first selected token, then generation. Media time is wall time and includes visual work for mixed requests. Completion excludes file I/O and printing. The process-level physical footprint peak is an OS high-water mark. The standalone ASR series did not load vision weights.

CPU arm uses the existing Accelerate implementation. The selective arm vectorizes the downsampler activations on CPU and uses Metal for audio-only inputs with at least 64 encoder tokens in these tests. The integrated range is 64–256. All tested inputs were below the upper bound. Mixed audio overlaps the GPU vision pass on CPU. For audio-only, the 51 BF16 checkpoint tensors (140,378,112 bytes) map directly into shared Metal buffers. Each block fuses the gate/up projection with SiLU and packs the result in registers, then executes the down projection in the same submission.

Timing in the initial process-by-process screening drifted as decoder and vision load changed. The main series alternates both modes on adjacent requests in one process holding the same decoder and vision model. The high-water memory numbers come from separate per-arm processes.

### Paired audio and mixed series, NVFP4 output head

| Fixture | n per arm | Audio tokens | CPU media | New media | CPU TTFT | New TTFT | CPU completion | New completion | Same tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Speech, 3.96 s | 8 | 50 | 36.54 | 32.84 | 127.21 | 121.12 | 274.16 | 266.61 | yes |
| LibriSpeech, 7.06 s | 8 | 89 | 54.01 | 44.87 | 173.29 | 158.88 | 485.33 | 471.46 | yes |
| Speech at 5 dB SNR | 8 | 89 | 54.17 | 41.26 | 183.02 | 166.02 | 517.70 | 492.53 | yes |
| Speech, 18.9 s | 8 | 237 | 121.48 | 94.75 | 414.25 | 374.03 | 1595.39 | 1513.62 | yes |
| Spoken counting question, 512 px | 8 | 37 | 88.21 | 88.22 | 395.99 | 391.69 | 748.61 | 744.21 | yes |
| Spoken geography question, 512 px | 8 | 48 | 83.52 | 83.29 | 408.58 | 406.76 | 439.23 | 437.32 | yes |
| Spoken OCR question, 768 px | 3 | 35 | 2090.41 | 2079.48 | 2614.86 | 2562.05 | 2815.11 | 2780.13 | yes |
| Long audio + OCR image, 768 px | 3 | 237 | 2118.14 | 2139.04 | 2879.79 | 2931.81 | 2923.02 | 2973.14 | yes |

### Initial full-suite screening, NVFP4 output head

| Fixture | n per arm | Audio tokens | CPU media | New media | CPU TTFT | New TTFT | CPU completion | New completion | Same tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Speech, 3.96 s | 8 | 50 | 35.22 | 32.01 | 104.46 | 90.70 | 218.87 | 181.00 | yes |
| LibriSpeech, 7.06 s | 8 | 89 | 50.52 | 36.71 | 150.06 | 119.24 | 401.47 | 322.64 | yes |
| Speech at 5 dB SNR | 8 | 89 | 52.51 | 35.73 | 150.21 | 119.42 | 402.68 | 322.45 | yes |
| Stereo, 44.1 kHz | 8 | 89 | 52.00 | 36.27 | 154.77 | 120.02 | 417.65 | 322.01 | yes |
| Proper names | 8 | 53 | 37.03 | 32.45 | 111.75 | 92.21 | 304.30 | 237.64 | yes |
| Speech, 18.9 s | 8 | 237 | 118.67 | 85.89 | 361.08 | 276.20 | 1239.59 | 975.36 | yes |
| Digital silence | 8 | 0 | 0.00 | 0.00 | 0.08 | 0.08 | 0.08 | 0.08 | yes |
| Spoken counting question, 512 px | 8 | 37 | 81.14 | 72.77 | 326.29 | 275.11 | 601.58 | 540.38 | yes |
| Spoken geography question, 512 px | 8 | 48 | 71.50 | 64.63 | 341.56 | 300.99 | 366.31 | 323.10 | yes |
| Spoken OCR question, 768 px | 8 | 35 | 1933.85 | 1896.20 | 2391.14 | 2307.08 | 2553.78 | 2453.70 | yes |
| Quiet speech | 8 | 89 | 51.76 | 37.27 | 145.16 | 120.31 | 382.45 | 327.02 | yes |
| Long audio + OCR image, 768 px | 8 | 237 | 1937.48 | 1867.99 | 2611.26 | 2474.77 | 2646.60 | 2503.06 | yes |

### Isolated speech series, NVFP4 output head

| Fixture | n per arm | Audio tokens | CPU media | New media | CPU TTFT | New TTFT | CPU completion | New completion | Same tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Speech, 3.96 s | 8 | 50 | 65.27 | 33.70 | 178.49 | 126.20 | 343.40 | 281.08 | yes |
| LibriSpeech, 7.06 s | 8 | 89 | 90.74 | 43.84 | 241.15 | 170.76 | 569.19 | 506.88 | yes |
| Speech, 18.9 s | 8 | 237 | 198.55 | 94.97 | 486.01 | 353.42 | 1565.23 | 1475.98 | yes |

### BF16 output-head check

| Fixture | n per arm | Audio tokens | CPU media | New media | CPU TTFT | New TTFT | CPU completion | New completion | Same tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Speech, 3.96 s | 3 | 50 | 36.90 | 34.07 | 125.43 | 123.44 | 293.51 | 291.36 | yes |
| Speech at 5 dB SNR | 3 | 89 | 54.50 | 40.50 | 175.97 | 157.64 | 539.01 | 516.00 | yes |
| Speech, 18.9 s | 3 | 237 | 121.45 | 92.14 | 381.70 | 347.77 | 1679.00 | 1762.01 | yes |
| Digital silence | 3 | 0 | 0.00 | 0.00 | 0.09 | 0.08 | 0.09 | 0.08 | yes |
| Spoken geography question, 512 px | 3 | 48 | 101.90 | 105.15 | 460.04 | 473.92 | 502.00 | 514.87 | yes |
| Quiet speech | 3 | 89 | 53.52 | 42.21 | 194.51 | 181.02 | 596.29 | 575.43 | yes |

All 12 screened fixtures emitted identical token sequences in both arms. Both arms had 8 word edits across 171 reference words in the speech subset. The two 768 px OCR responses were incorrect in both arms. The integrated encoder also passed six CLI checks and an embedding comparison on four speech clips. The largest observed relative RMS embedding drift was 0.21%.

Combined series, separate processes maximum physical peak, 3305 MB CPU and 3283 MB selective.

## Vision and text tuning

Original record `metal-m5-tuning.xjrdT1a3/README.md`

Each row compares two warm workers on the same MacBook Air. Elapsed time includes request delivery, preprocessing, prefill and the complete reply. Two warm-up pairs per input were excluded. Workload order rotated, and the first engine alternated on consecutive rounds. Input lengths, generated IDs, frame times and video metadata had to match in each pair. A match is a regression check against the original engine, not a factual correctness score.

The reference already includes the new video path. NVFP4, BF16, image resolution, sampled frames and audio were kept fixed. The combined run compares the original executable from the multimodal checks to the tuned release. The validation and HD runs use release binaries built with the same testing-enabled flags. These development timings are not new comparisons with Ollama or MLX-VLM.

### Vision kernel

The repository sweep covered 70 distinct variants and 582 valid shape and variant combinations. All 6,402 checks including warm-ups matched the reference byte for byte. The selected 32 × 32 tile with 16 SIMD groups and a 32-tile band reduced median GPU time by 2.6–15.4% across the nine shapes in the separate paired run. The fastest individual variant varied by shape. See direct GPU measurements for the split and fused paths across nine padded row counts. Compare rounds 1–10. The sweep scripts and CSVs describe the exploration. Full encoder checks compared all projected values for six grids with identical text dumps. Kernel checks include prefill shapes outside the selected dispatch policy. The pipeline thread limit is not a register count. Neither physical DRAM bytes nor GPU energy were measured here.

### Combined changes

| Input | Prompt tokens | Output tokens | Median before, ms | Median after, ms | Time change | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| video | 319 | 1 | 255.86 | 236.24 | -7.7% | 7/10 |
| image | 284 | 8 | 283.15 | 280.29 | -1.0% | 8/10 |
| mixed | 348 | 20 | 563.05 | 547.99 | -2.7% | 7/10 |
| text160 | 147 | 1 | 100.00 | 80.37 | -19.6% | 10/10 |
| text224 | 211 | 1 | 144.86 | 113.77 | -21.5% | 10/10 |
| text320 | 307 | 1 | 168.85 | 162.91 | -3.5% | 8/10 |
| text448 | 435 | 1 | 250.81 | 234.24 | -6.6% | 9/10 |
| text512 | 499 | 1 | 240.42 | 249.10 | +3.6% | 7/10 |
| text672 | 659 | 1 | 283.68 | 280.15 | -1.2% | 5/10 |
| av | 374 | 10 | 427.17 | 422.36 | -1.1% | 8/10 |

### Different prompts and longer answers

| Input | Prompt tokens | Output tokens | Median before, ms | Median after, ms | Time change | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| battery temperature | 111 | 22 | 338.16 | 337.30 | -0.3% | 3/5 |
| network usage | 153 | 13 | 272.07 | 259.17 | -4.7% | 5/5 |
| available memory | 209 | 13 | 343.06 | 302.22 | -11.9% | 5/5 |
| read latency | 293 | 19 | 442.57 | 422.31 | -4.6% | 2/5 |
| video | 317 | 24 | 626.05 | 613.95 | -1.9% | 4/5 |
| image | 2068 | 14 | 1954.88 | 1949.48 | -0.3% | 3/5 |

### HD sanity check

| Input | Prompt tokens | Output tokens | Median before, ms | Median after, ms | Time change | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| hd | 8285 | 3 | 8896.29 | 8422.36 | -5.3% | 2/2 |

### Vision only before text tuning

| Input | Prompt tokens | Output tokens | Median before, ms | Median after, ms | Time change | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| video | 319 | 1 | 269.31 | 250.52 | -7.0% | 4/8 |
| image | 284 | 8 | 268.84 | 275.70 | +2.6% | 5/8 |
| mixed | 348 | 20 | 541.43 | 538.36 | -0.6% | 5/8 |
| large | 2062 | 3 | 1312.54 | 1293.97 | -1.4% | 6/8 |

### Vision only with worker order reversed

| Input | Prompt tokens | Output tokens | Median before, ms | Median after, ms | Time change | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| video | 319 | 1 | 289.78 | 291.11 | +0.5% | 10/18 |
| image | 284 | 8 | 309.64 | 309.74 | +0.0% | 10/18 |
| mixed | 348 | 20 | 587.93 | 588.98 | +0.2% | 10/18 |

The 499-token case uses the unchanged full-chunk schedule. The very short runs do not establish sustained throughput. HD has only two measured pairs. File-backed mappings still use physical memory. Reported peaks use the engine’s process high-water metric.

## Media shape sweep

Original record `metal-shapes.MgO2Q6mp/README.md`

The control is the preceding video-enabled MetalEngine build. Both workers used the installed LFM3 Omni checkpoint with unchanged precision, images, frame counts, audio and token limits. Both builds used release optimization and Swift testing enabled. The control executable and bundle matched the prior build before edits. This run does not compare other runtimes.

### Complete requests

Two warm-up pairs per case are excluded. Each engine stayed loaded. The first worker alternated, and the cases rotated. Wall time runs from the JSON write through the complete response. The same input length, generated IDs, video metadata and frame timestamps were required in each pair. Output parity alone cannot establish answer quality. Peak memory is the highest process footprint reported over each measured suite.

| Case | Pairs | Median wall ms before → after | Change | Faster pairs | Median preparation ms before → after |
|---|---:|---:|---:|---:|---:|
| av | 6 | 418.94 → 412.67 | -1.5% | 3 | 140.85 → 135.96 |
| image | 6 | 261.55 → 257.52 | -1.5% | 5 | 45.23 → 43.09 |
| large | 6 | 1199.87 → 1174.15 | -2.1% | 3 | 511.62 → 490.63 |
| mixed | 6 | 525.64 → 520.07 | -1.1% | 4 | 125.37 → 120.42 |
| video | 6 | 228.78 → 223.21 | -2.4% | 5 | 87.50 → 84.07 |

| Case | Pairs | Median wall ms before → after | Change | Faster pairs | Median preparation ms before → after |
|---|---:|---:|---:|---:|---:|
| image | 5 | 1351.47 → 1349.10 | -0.2% | 2 | 516.24 → 506.97 |
| video | 5 | 485.16 → 481.87 | -0.7% | 3 | 90.38 → 88.81 |

| Case | Pairs | Median wall ms before → after | Change | Faster pairs | Median preparation ms before → after |
|---|---:|---:|---:|---:|---:|
| hd | 3 | 5306.27 → 5232.72 | -1.4% | 3 | 2337.55 → 2253.34 |

The reverse run uses different prompts and worker order. The HD clip is HEVC at 1920 × 1088 with seven sampled frames, 8,285 input tokens and a three-token reply. Three pairs are a sanity check. Cases with narrow margins or split votes do not establish consistent speedups.

### Encoder plus projector

The rotating sweep uses 12 grids and ten measured pairs per grid, with fresh deterministic image tensors. All 120 projected FP32 buffers matched by SHA-256. The 96-patch case showed launch-order sensitivity after the largest input. The follow-up warms each arm with the exact shape immediately before each block and reverses order between rounds. It includes ten measured pairs per shape. GPU times are medians of per-block means. Energy is mean device-wide IOReport energy per encoding during each timed block, including host submission and readback. The meter does not isolate this process. DRAM energy does not measure bandwidth. Hashing the last output occurs after each block.

| Patches | Calls per block | GPU ms before → after | Change | Faster blocks | GPU energy change | DRAM energy change |
|---:|---:|---:|---:|---:|---:|---:|
| 96 | 36 | 7.94 → 7.407 | -6.7% | 10/10 | -1.2% | -9.1% |
| 308 | 18 | 19.449 → 18.447 | -5.2% | 8/10 | +2.7% | -18.1% |
| 1024 | 8 | 46.734 → 44.938 | -3.8% | 8/10 | -3.0% | -13.5% |
| 2040 | 4 | 92.74 → 90.251 | -2.7% | 7/10 | -4.6% | -11.6% |
| 8160 | 1 | 563.94 → 556.546 | -1.3% | 8/10 | -1.6% | -7.0% |
| 308 | 24 | 19.264 → 18.645 | -3.2% | 23/24 | -1.5% | -16.7% |

The last row is a separate 308-patch retest with longer blocks and balanced ABBA order. GPU energy per image and per generated text token are different measurements.

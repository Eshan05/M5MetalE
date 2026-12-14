# MetalEngine on one M5 MacBook Air

An engineering handoff for someone proposing the next optimization. This covers the local LFM3 Omni implementation, the experiments we kept out of it and the evidence behind those decisions. The review includes the working tree based on `a4b3ed5`. That commit by itself lacks later changes. Older measurements used earlier builds. Never add percentages across trials.

## The question for a reviewer

> What specific change could remove enough work to improve sustained single-stream 32K decode, four independent active requests, or uncached multimodal latency on this M5 Air? Pick one. Identify the current bottleneck, estimate the saving in milliseconds, bytes or joules, explain how the idea differs from the trials below, and give the cheapest experiment that could disprove it. Keep the same model, context, resolution, frames, audio and output budget. Separate any precision or quality change. Include a case where the idea could regress.

**High-value targets still open**

- Sustain 100 tok/s near 32K for 15 minutes with less than 4% slowdown. Stretch goal of 120 tok/s. Count user-visible delivery and separately measure GPU execution.
- Reach 415.1 aggregate tok/s across four independent requests at comparable per-request latency. Also handle uneven lengths, cancellations and arrivals during long prefill.
- Preserve at least 30% lower peak and p95 memory on comparable media requests. Aim for 1.5× faster on difficult image and spoken-image cases, including first visible text as well as completion.
- Beat MLX-VLM on GPU joules per token while keeping the whole-request energy advantage. Keep cold starts, warm starts and heat-soaked runs separate.

Prefer a material end-to-end win or a clear memory, energy or tail-latency win. A small change can be worth keeping when it also simplifies the implementation. A fast isolated kernel with a narrow shape range needs a much stronger case.

## Machine and model

- **MacBook Air Mac17,3**, fanless Apple M5, 10 GPU cores, 24 GiB unified memory. Local inventory at review time was macOS 26.6 and Swift 6.3.3. Apple GPU family 10, 32-lane SIMD groups and a 32 KiB threadgroup memory budget for the tested tile schedules.
- Swift host, runtime-compiled Metal Shading Language, cached pipelines, shared buffers, Metal 4 Metal Performance Primitives (MPP) TensorOps for eligible matrix work. These use the GPU's matrix accelerators. We have no Apple Neural Engine execution result. CPU paths use Accelerate and native media frameworks.
- [LFM3 Omni checkpoint and fixtures](../evals/long-context/manifest.json) from the local Ollama store. 24 text blocks, width 2,048, feed-forward width 7,680, 13 gated short convolutions, five sliding-attention and six full-attention blocks. 16 query heads share four KV heads, dimension 128. Vocabulary 128,000. Context limit 32,768 including output.
- Text matrix weights are NVFP4, with E2M1 values, E4M3 scales per 16 weights and a global FP32 scale. The **output head** is a separate choice. The local CLI normally uses a quantized NVFP4 head, INT8 full KV and FP32 sliding KV. BF16 head remains available. Several media controls use BF16 head, FP32 KV and a shorter capacity. The OpenCode worker has its own settings. Match the actual runner.
- [Runtime overview](USAGE.md) · [model code](../Sources/MetalEngine/Models/LFM3/) · [Metal kernels](../Sources/MetalEngine/Shaders/) · [benchmarks and methodology](PERFORMANCE.md)

## Reference points for new proposals

The [release replay](../evals/m5-air/rerun-2026-12-14/README.md) gives comparable controls for these workloads. Later attention, prefix and prefill work has its own tests. Rebuild a current control before evaluating a change.

| Workload | Recorded result | What the number means |
|---|---|---|
| Warm short CLI | 115.52 NVFP4 vs 88.17 BF16 tok/s | Ten 128-token replies per head. Quantized-head worker peaked at 1,587 vs 1,257 MB. Extra head storage and changed logits matter. |
| Cached 32,640-token prompt | Prepared 94.29 vs serial 88.84 tok/s, p95 gap 11.33 vs 12.41 ms | 24 pairs, identical IDs. Prompt processing excluded. |
| Sustained cached 32K | 92.73 tok/s over 15 minutes with four-row kernels, p95 gap 12.29 ms | 652 repeats of one fiction prompt. Slowest minute 80.78, fastest 96.77. The answer included a known unsupported attribution. |
| Four active, 128 tokens each | 333.8 vs Ollama 261.8 aggregate tok/s | Two NVFP4-head bursts per side. BF16 control 272.7 vs 257.1. Uneven BF16 211.3 vs 198.7. |
| Warm HTTP | 111.6 vs Ollama 84.1 delivered tok/s | Eight pairs. Counts matched, all eight texts differed. |
| Images and spoken images | 1.98× and 1.90× faster complete answers than Ollama | Six image pairs and four mixed pairs on a fixed correct-answer subset. Two mixed encodings of one question. Both engines missed the separate OCR challenge. |
| Media memory | Minimum relative reduction 46.8% lifetime peak, 48.3% sampled p95 | All 12 pairs, including OCR. Largest peaks 2,443 vs 4,690 MB. Earth exceeded the original 2,410 MB absolute target. Ollama parent excluded. |
| Speech synthesis | First playable PCM median 53 vs 74 ms, p95 71 vs 126 ms. Synthesis 5.71× vs 5.14× real time | 24 matched Metal/Ollama pairs. Metal WAVs reproduced prior seeded Metal output. Listening quality was not scored. |

[MLX-VLM comparison](PERFORMANCE.md) used MLX-VLM 0.8.4 and MLX 0.32.5. Across 12 short and 2K requests, decode was 103.7 vs 82.7 tok/s, or 87.5 for MetalEngine with BF16 head. Four of twelve default replies matched exactly. In two 32,585-token code-review trials, decode was 96 vs 66.5 tok/s, yet first token took 16.68 vs 16.14 s and total time was 18.00 vs 18.06 s. **Cold long-prompt prefill can erase almost the entire decode lead.**

### Where the time and energy go

- [Instrumented 32K profile](../evals/m5-air/profile/README.md) after normalization fusion attributed 46.2% of sampled GPU time to FFN gate/up/down, 21.9% to full attention and reduction, about 10% to vocabulary projection and 21.9% to the rest. Split timing changed execution. The split sum was 12.76 ms/token and uninstrumented GPU time was 12.16 ms/token. These shares are useful for choosing experiments.
- One logical read of the FFN matrices costs about 637 MB/token. Including other packed matrices, head and caches gives about 1.19 GB/token near 32K. Multiplying by 100 or 120 tok/s gives 119 or 143 GB/s. The machine specification is 153 GB/s. A 256 MiB checksum probe delivered 122.9 GB/s. Cache reuse, extra reads and other clients make a hard ceiling from those numbers unjustified.
- GPU work occupied about 97% of one prepared run. At unchanged GPU time, removing all host gaps would have moved 93.18 to roughly 95.8 tok/s. Switching Swift to C alone has a limited budget. At 92.73 tok/s we need to remove about **0.78 ms/token** to hit 100, or **2.45 ms/token** for 120, under the same conditions.
- We tried device counter discovery, command timestamps, split-stage profiling, Xcode Instruments/xctrace captures, IOReport energy and device memory-controller histograms. The captures did **not** yield reliable per-kernel occupancy, register spills, instruction stalls, cache misses or actual physical DRAM bytes. The histograms undercounted a known read workload. Those measurements remain valuable.
- [24 warm text requests per engine](../evals/m5-air/energy/text.csv), including prefill, 3,072 output tokens each. Combined GPU + CPU + DRAM estimates were MetalEngine **170.73**, MLX-VLM **201.88**, Ollama **233.95 mJ/token**. GPU alone was **116.83**, **106.92**, **139.29** respectively. MetalEngine needs roughly 8.5% lower GPU energy to tie that MLX-VLM control. These are device counters, with other clients and no whole-system battery accounting.
- [Thermal replays](PERFORMANCE.md#four-row-layout) used the same opt-in four-row approach. Sessions averaged 92.73, 85.93 and 55.84 tok/s. Corresponding final-ten-minute GPU estimates were 10.07, 5.27 and 2.62 W, with 107.00, 65.05 and 47.62 mJ/token. macOS chose the operating point. We did not set wattage. Short runs near 100 and GPU-only rates above 100 do not establish sustained delivery.

## 1. Text decode and memory movement

[Early work](TUNING-HISTORY.md) · [optimization notes](OPTIMIZATIONS.md) · [decoder](../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) · [packed GEMV](../Sources/MetalEngine/Shaders/nvfp4_gemv.metal)

**Kept**

- Moved from synchronized per-operation execution to a command buffer per forward step, cached scalar constants and pipelines, pooled scratch and moved the vocabulary head and argmax to GPU. An early intermediate step dropped from about 810 to 44.6 ms/token. Later kernels brought this down further.
- Memory-mapped weights where possible, removed duplicate host representations and reused buffers. One early RSS series fell from roughly 4,440 MB to 1,897 MB with BF16 head or 2,258 MB with NVFP4 head. These are historical RSS figures. Current release tests use physical footprint.
- Implemented cached autoregressive decoding with rolling convolution history, attention caches, parallel RMS normalization, fused post-normalization/residual, convolution/gating, combined projections and normalization/RoPE writing directly to KV. Early incremental-vs-recompute logit maximum difference was 1.9e-5.
- Kept packed NVFP4 weights through the single-token path. SIMD reductions, register unpack, multiple output rows sharing input work, and fused gate/up activation avoid wholesale expansion. Prepared decode overlaps CPU command encoding with GPU execution. The GPU selects the token and the [host passes its ID](../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) to the next step.
- [Prepared single-stream fusion](../evals/m5-air/ffn/README.md) combines the post-operator RMS, residual and next normalization twice per layer, saving 48 dispatches/token. A matched pass went 112.17 → 115.45 tok/s at 4K and 92.46 → 95.30 near 32K. Long-context p95 fell 11.54 → 10.92 ms. Retained FP32 reduction order. Other modes have fallbacks.

**Available as explicit options**

- [Paired rows](../evals/m5-air/energy/README.md) reuse activations across output rows per SIMD group. Estimated GPU energy/token fell 7.95% pooled and 6.29% in a longer check. Fiction initially lost throughput and p95. The flag is `--paired-rows`.
- [Four rows and paired unpack](../evals/m5-air/energy/fused.md) use two gate rows, four down and vocabulary rows, and two square-projection rows in the tested speed layout. Six schedules varied row reuse and threadgroup width. Confirmation gained 5.28% throughput and saved 5.12% GPU energy pooled. Fiction p95 rose 18.64 → 20.33 ms. Paired unpack verified 361,472 FP32 values byte-for-byte. `--four-rows` refers to matrix outputs within one request, independent of four-user batching.

**Rejected, mixed or superseded**

- Straight concatenation of gate and up projections alone gave no meaningful benefit. A launch sweep over 80 configurations and six shapes gave under 1% on the major FFN and head shapes. Adjacent gate/up words and scales, then pages of 128 blocks with scales after data, moved a 24-layer sweep from 4.923 to 4.883 and 4.873 ms. Repacking time and extra copies were excluded. Simple alternate unpackers and a single-exponential sliding path were inconclusive.
- A lossless scale-compression probe already tried a per-matrix 16-code window, nibbles, exception bitmap and slow path. Story 101.33 → 100.38 tok/s, code 108.93 → 111.08, with peak up roughly 73–88 MB. Three samples per arm. Broader lossless **weight** compression remains a separate hypothesis.
- An early partial RMS fusion had an interval crossing zero. The later integrated two-boundary version above worked. [One-barrier RMS follow-up](../evals/m5-air/sweep/README.md) simplified the path but hot pairs measured 75.93 → 74.34 tok/s with an interval including a tie. No sustained speed claim.
- Queuing a further GPU step ahead with alternate history passed stop/cancel/resume checks but went 75.32 → 71.78 tok/s, p95 17.06 → 17.91 ms. GPU energy fell. Keeping prepared encoding was the better latency choice.

## 2. Attention, context and prefix reuse

[Grouped attention and banding](../evals/m5-air/attention/README.md) · [GQA shader](../Sources/MetalEngine/Shaders/lfm3_gqa.metal) · [prefix measurements](../evals/m5-air/README.md)

- **Kept.** Sliding layers use bounded FP32 rings with 1,024 physical rows and a 256-row attention window. Full layers use INT8 pages with aligned vector payloads and half-precision scales. Packing reduced 144 to 136 bytes per 128-component vector, about 204 MiB for full KV at 32K and 224 MiB with sliding KV, down from 236 MiB.
- **Kept.** Long decode splits the KV range and reduces partial softmax results. Sharing KV across four query heads was initially limited to long contexts. Extending the dispatch to 257–8,191 positions gained 1.66% at 4,096 and 3.89% at 7,936, with estimated GPU energy down 5.50% and 7.97%. Short contexts keep the small path. One 4K code-review p95 rose 9.59 → 9.77 ms.
- **Kept.** Grouped long prefill reused KV across adjacent heads, cutting median paired prompt time 7.2% in six pairs. Unpack one band of 4,096 positions at a time to FP16, carry FP32 online softmax state and specialize causal masking. Staging shrank 64 → 8 MiB. Peak 1,763 → 1,689 MB, prefill 16.697 → 15.968 s. A separate replay saved only 0.34% total time. Memory is the more reliable gain.
- **Failed alternatives.** Split spans of 128/256/512/1,024, unrolling, scale shuffles and alternate addressing did not displace 512 near 32K. The first banding version cost 1.41% prompt time. [Direct INT8 tile expansion](../evals/m5-air/experiments/README.md) matched FP32 output but cost 79.00 or 153.82 ms versus 26.43 ms for staged 512 × 32K attention. It repeated dequantization for query tiles and head groups.
- **Rejected lower precision.** A full-KV INT4 probe reduced logical payload 204 → 108 MiB but retained the INT8 allocation in the harness. A kernel moved only 283.39 → 281.20 µs. Four of seven outputs changed and both arms passed only three tasks. No demonstrated quality-safe process memory win.
- **Kept in the agent worker.** Reuse exact matching token prefixes within scope, including shared system instructions. Keep copy-on-write checkpoints, rolling state, bounded inactive storage (64 MiB, 16 slots) and eviction. Reusing 32,621 of 32,644 tokens cut one resumed turn from about 15 s to 91–112 ms. A branch sharing 32,256 tokens took 288–304 ms. An earlier full snapshot cost about 408 MB extra. The copy-on-write replay added roughly 2–3 MB. All 128,000 logits matched at 16 restoration points with identical chunking.
- **Limit.** Two unrelated 32K chats evicted the older entry. A 256 MiB inactive budget returned in 147 ms but increased peak by 8.7% in one check. This solves serial reuse. Sharing attention reads across simultaneous requests with identical prefixes remains a distinct experiment.

## 3. Text prefill and M5 matrix accelerators

[Prefill shader](../Sources/MetalEngine/Shaders/lfm3_prefill.metal) · [FFN results](../evals/m5-air/ffn/README.md) · [tile search and replay patches](../evals/m5-air/tile-search/README.md)

- **Kept separate algorithms by shape.** One-token decode streams packed weights with GEMV. Many-token prefill amortizes a weight tile across rows with TensorOps. Packing an entire expanded model would give away the memory advantage. We use runtime Metal 4 compilation, feature checks, shape guards, padded tails, round-to-nearest-even BF16 conversion and FP32 accumulation.
- **Early real projection.** For [M, 2048] × [2048, 7680], M = 83 / 247, scalar packed GPU ran 2.662 / 7.591 ms. Full BF16 expansion plus matmul ran 0.891 / 1.170 ms. Packed MLX control ran 0.634 / 1.084 ms. Corrected fused K=64 tile unpack and multiply ran 0.393 / 1.016 ms. These are GPU projection timings from development, with run-to-run variation.
- **Failures worth remembering.** First tile-grid tests returned untouched output. One K-loop fusion returned only partial sums and cost 1.28 / 2.63 ms. Verify destination strides, offsets, full K accumulation across tiles, partial rows and sentinel coverage. Use explicit accumulation. A command buffer succeeding says little about correctness. An earlier 0.03 ms vision dispatch did no useful work.
- **Kept.** Multiple SIMD groups reuse unpacked BF16 tiles in threadgroup memory. Padded lengths through 64 use compact tiles for suitable K. Full chunks can use four SIMD groups and K=256 tiles. Intermediate lengths use 32 or 64 rows and shape-dependent grouping including 3, 5 or 7 groups to reduce padding. Normal prompt chunks are 512 tokens. Single-buffer scheduling remains in the engine.
- **Kept for 97–512 rows.** Fuse gate and up projection, FP32 SwiGLU and BF16 packing before the down projection. A 512-row chunk avoids 60 MiB of logical intermediate reads/writes per layer, or 1,440 MiB across 24 layers. Eligible isolated cases gained 2.5–8.0%. Four smaller cases lost. All 192 chunk score vectors matched, total wall time fell 2.21%. Fresh 32K median paired improvement was 1.11%, four wins in six, with peak about 1,680 → 1,621 MB. No one-token decode gain.
- **Reverted after full-model tests.** Offline search varied M/N/K tiles, SIMD groups, traversal, one vs two threadgroup weight buffers and issue order. Two 32 × 256 BF16 slots use all 32 KiB. We checked 11,822 timed dispatches across 1,880 combinations, then full forwards and append boundaries. A 416-row down projection improved 26.78% alone and one complete forward improved 5.39% or about 8.7 ms. Across affected cases the median saving was about 1.93%. An earlier 288-row candidate lost 35 of 36 comparisons. Full 512-token chunks and decode were unchanged. The patches remain replayable. A new search needs a mechanism that helps common shapes or changes the data movement.

## 4. Independent streams and scheduling

[Scheduler](../Sources/MetalEngine/Scheduling/) · [partial-batch sweep](../evals/m5-air/sweep/README.md) · [experimental scheduler and batch kernels](../evals/m5-air/experiments/README.md)

- **Kept.** Continuous batching with up to four independent states. Share weight reads across rows in projections and the head, retain per-session KV and convolution state, compact active rows and support refill. Optional grouped short-prompt admission helps simultaneous arrivals when idle. Distinguish four active rows throughout from bursts that drain to three, two or one.
- **Kept narrowly.** Short FP32 attention for two and three active rows improved 179.32 → 185.21 and 230.40 → 239.79 aggregate tok/s with lower p95 gaps. This does not accelerate the four-full-row section.
- **Rejected.** A broader partial-batch change helped one 64/96/128/160-token mix but lost 5.8% on an alternate two-request set. One three-request BF16 p95 gap doubled despite less GPU work. Four-way convolution improved under 1%. Batch normalization fusion reached 264.7 → 272.4 tok/s on one case but cost 38.75 → 39.23 GPU mJ/token and dropped 255.1 → 254.6 on uneven lengths.
- **Kept existing geometry.** All-layer gate/up/down sweep with two, three or four active rows, 64/128/256 threads and two/four down rows per SIMD group. 216 samples. The 128-thread, two-row control won at width four with 5.95 ms. Smaller-width gains were at most about 0.36%.
- **Kept for [continuous HTTP](../evals/m5-air/second-pass/http/).** The original 4,608-token probe cut the worst gap from 1,335 ms to 167 ms at 512-token yields and 92 ms at 256. The HTTP worker now rotates partial prompts at 512 tokens alone or 256 alongside streaming clients. Across four measured pairs per arm, the median maximum gap fell from 1,369 to 91 ms. The incoming client waited 225 ms longer and active p95 gaps rose from 9 to 87 ms. Use `--serial` for the separate prefix-cache path.

## 5. Speculative execution

[Greedy verification](../evals/m5-air/speculation/README.md) · [scratch and index trials](../evals/m5-air/experiments/README.md)

All of these used the same checkpoint. Serial greedy generation remains the reference. No second draft model is required by the engine.

- **Adaptive n-gram prompt lookup** with exact verification and rollback improved pooled throughput 79.27 → 81.71 tok/s across 36 cached 32K pairs. GPU energy was effectively flat and p95 worsened for every prompt. Fixed proposals and Jacobi-style guesses were also tried. One Jacobi comparison delivered 63.03 vs 86.91 serial tok/s.
- **Workload dependence.** In a separate trial fiction rose 90.72 → 115.63 but p95 grew 11.70 → 18.45 ms. Code review fell 89.03 → 86.43. Copy-heavy extraction rose 108.37 → 295.60 while preserving the wrong answer. Explanation and Python generation accepted zero proposals. A copy benchmark cannot predict novel generation.
- **Compact rollback.** Staging only tentative convolution rows reduces the calculated payload by 60%. The local checkpoint has **13 text convolution layers**. The [verifier](../evals/m5-air/speculation/Verify.swift) and [compact patch](../evals/m5-air/experiments/compact.patch) imply 13 × (6 + 4) × 2,048 × 4 = 1,040 KiB, falling to 13 × 4 × 2,048 × 4 = 416 KiB. Older notes used ten layers and quoted 800 → 320 KiB. This corrects payload arithmetic only, without claiming process savings. A 32 KiB direct index sacrificed accepted guesses. A linked suffix index up to 96 KiB recovered acceptance and cut median index setup from 2.19–5.02 ms to 0.14 ms without a convincing overall gain.
- **Early exit and layer skipping.** Screened 21 same-model draft configurations. Tried the first 8 or 12 layers plus the final four, and 22 or 23 leading layers. Full model verified both positions. At 32K, code review lost 12.6–19.8%, fiction lost 5.4–14.5%. Acceptance of 63–79% failed to cover drafting and verification. Gaps grew substantially. All 12,800 timed IDs matched the greedy controls. A cheaper verifier or demonstrably better proposals would change the economics.

## 6. Vision, images and video

[Vision scheduling and fusion](../evals/m5-air/vision/README.md) · [image preparation](../evals/m5-air/sweep/README.md) · [media experiments](../evals/m5-air/experiments/README.md)

- **Kept.** Moved eligible patch embedding, Q/K/V/output, FFN and projector matrices onto BF16 TensorOps with FP32 accumulation. Shared activation casts, tiled online attention and fused normalization/packing. At 308 patches, extending the early FFN-only path cut tower plus projector 214.2 → 45.9 ms. The all-BF16 activation path had about 0.12% mean and 4% maximum relative difference vs an FP32 reference in that early check. Truncating casts previously made error worse. Later exact comparisons use the corrected implementation as control.
- **Kept.** Schedule 32 × 64 output tiles in bands of up to 32 row tiles, so a 1,024-wide BF16 activation visits a region of about 2 MiB instead of sweeping about 16 MiB at 8,160 patches. Small inputs through 1,024 patches keep their order. A local vision FFN sweep covered 70 variants, 582 valid shape/configuration combinations and 6,402 byte-matched checks including warmups.
- **Kept.** Fuse vision residual/RMS packing, gate/up and SwiGLU using 32 × 32 tiles with 16 SIMD groups or eight for small odd tile counts. Avoid up to 320 MiB logical FFN intermediates per layer at 8,192 rows. Reuse vision scratch, normalize Q/K and apply two-dimensional RoPE in place. A local mixed memory check went about 1,976 → 1,764 MB. Avoid conflating buffer size with DRAM traffic.
- **Kept selectively.** Reuse RGB interpolation taps and parallelize oversized preparation across up to four CPU threads. One large Earth preparation fell 222.6 → 45.6 ms. Across the sweep preparation improved 3.45× but first ID only 1.015× and completion 1.014×. Applying parallelism everywhere hurt a 1080p case.
- **Video path.** Native default decodes timestamped paired frames with synchronized soundtrack, includes hardware H.264/HEVC decode with fallback, supports a separate WAV question and optional movie mute. Explicit two-to-four-frame input keeps the lightweight path. Native handling includes odd frame counts. A temporal end-color question with sound still failed. Format support and temporal reasoning are different checks.
- **Opt-in [visual reuse](../evals/m5-air/second-pass/features/).** The initial 16-entry prototype took the invoice from 1,089 to 604 ms. The media worker now requires an explicit byte budget and session ID. A shared LRU caps retained FP32 features at 64 entries and up to 64 MiB. In the 16 MiB release check 48 of 48 repeats improved with 19–45% lower median first-ID latency. Session isolation, targeted reset, eviction, changed content, fresh questions and audio were tested. Process peak includes more than cached rows.
- **Prototype only, video overlap.** Hardware decode produces ordered pairs while vision consumes them. A 20-second loop improved about 986 → 909 ms to first ID. The prototype reopened the clip, had an unbounded queue on finite fixtures and lacked a software fallback. Bound the queue, preserve timestamps and handle cancellation before evaluating long clips.

## 7. Audio input, mixed inference and speech output

[Audio encoder](../Sources/MetalEngine/Models/LFM3/Audio/AudioEncoder.swift) · [audio TensorOps](../Sources/MetalEngine/Shaders/audio_tensorops.metal) · [speech depth kernels](../Sources/MetalEngine/Shaders/speech_depth.metal) · [inference controls](../Sources/MetalEngine/Inference/)

- **Kept.** Accelerate CPU matrix work, optimized downsampling and attention over local audio windows. An early cold CPU encoder check fell roughly 2,326 → 310 ms including weight preparation, versus around 65 ms warm. Persistently expanding every BF16 weight to FP32 would double that payload. CPU audio can overlap GPU vision.
- **Kept selectively.** GPU TensorOps for audio-only inputs of 64–256 downsampled encoder tokens with CPU fallback. Map 51 BF16 tensors (140,378,112 bytes) into shared buffers, fuse gate/up and SiLU, and submit the down projection with them. On an 18.9-second clip, media processing fell 121 → 95 ms and completion 1,595 → 1,514 ms. Audio-only peak rose 2,246 → 2,270 MB. Long mixed OCR regressed 2,923 → 2,973 ms in one NVFP4-head series but improved 2,647 → 2,503 ms in the BF16 series. Routing every audio request to the GPU is unsupported by these tests.
- **Speech detection.** An exact decoded-PCM silence guard covers explicit transcription. Keep mixed requests reachable. A no-speech instruction fixed a noise example but fabricated on sine music and suppressed half-second speech. Loudness alone misses quiet speech. The optional SoundAnalysis screen rejected five nonspeech samples and preserved IDs on six speech controls. Broader noisy, short, quiet and multilingual sets are needed.
- **Speech synthesis.** GPU depth decoding uses a 16 × 16 tile for 12 slots. Combine the first four codebook predictions with the end of the backbone submission, then handle dependent reveals. CPU waveform synthesis overlaps the next GPU step. Keep seeded sampling order. In 136 warm frames, the backbone and first reveal took about 10.4 of 13.0 ms, remaining reveals about 2.53 ms, sampling about 0.11 ms. That makes sampler-only work a small target.
- **Rejected.** Ordered GPU sampling and a parallel scan were tried. The scan changed a waveform. Rotation reuse moved 5.773× → 5.804× real time, effectively flat. A separate depth variant moved first PCM 49.35 → 53.91 ms with essentially unchanged throughput. The narrower standalone tile and early combined passes did not establish a reliable broad win.
- **Optional sentence grouping.** A passage that looped to the 480-frame cap finished with grouping. End-marker success moved 27/28 → 28/28, normalized transcription matches stayed 23/28. Group boundaries reset decoder and codec history. Preserve the global budget, and check prosody, audible gaps, transcription and duration independently.

## 8. Correctness and checks against misleading wins

- The [fresh-context cases](../evals/long-context/README.md) reproduced all seven archived raw sequences. Three passed task checks. Code review, superseded decisions, missing evidence and exact formatting remained failures. Higher precision alone did not fix the wrong package name. Optional document mode checks identifiers against source evidence, retries once with evidence and returns UNKNOWN on continued failure. Score that separately.
- The release quality suite passed 16/26 on MetalEngine and 14/26 on Ollama, requiring every repeat to pass. Both failed some chart, invoice, music and noise cases. Both preserved negation in the three transcription trials, with median completion 258 vs 302 ms. On the printed number 7352, MetalEngine returned 4567 and Ollama 7569. Optional digit recognition uses separate image evidence. Never count these application checks as raw model gains.
- The original media batch order reached only three active requests. Reordering reached four. Eight native media batches matched serial outputs. The old sampled-video test reached only one active request. A queue depth of four by itself proves little about simultaneous GPU work.
- In an early image comparison, Ollama had cached 90 of 94 prompt tokens while MetalEngine used a different 83-token template. Retire the apparent 40 ms baseline. Keep first model ID, first visible text, first playable audio and final completion separate.
- [Reproduction tools](../evals/m5-air/repro/) · [archived controls](../evals/m5-air/historical/README.md) · [release data](../evals/m5-air/rerun-2026-12-14/summary.json). Compare fresh workers for process peak. Warm and cool runs, prefill, cache restore, decode and transport each need a stated timing boundary.

## Measurement protocol

The [optimization roadmap](../evals/m5-air/second-pass/) sets the experiment order. The following notes describe potential controls and measurements.

- **Share actual attention reads across independent streams with a common prefix.** Start with two and four 32K sessions at 0%, 50% and 95% verified common prefix. Share K/V reads while maintaining independent query reductions, suffixes, positions and session state. Compare against current independent batched attention and measure whether the shared portion is large enough. Existing copy-on-write checkpoints already address serial reuse.
- **Reduce first-use media copies and peak overlap.** Trace the vision output through host Float arrays into text embeddings. Try a direct GPU buffer handoff and lifetime-based reuse of buffers across nonoverlapping vision, audio and prefill phases. Existing per-stage pools already help. Measure unique inputs, concurrent requests and source replacement. Count the synchronization introduced by reuse.
- **Target GPU energy on the same fixed work.** Reprofile FFN, full attention, vocabulary and idle gaps under sustained heat. Explain the GPU-only energy gap to MLX-VLM. Use verified counters if available. A proposed change should predict which component falls, and by how much, before timing it.
- **Reduce packed weight bytes or reuse them across more useful work.** Show actual weight and scale distributions, bytes including metadata, random-access cost, transient and resident copies, and a decode path that can keep up with the old unpacker. A new scale codec must address the earlier exception-table loss. Measure novel code and explanation prompts alongside copying.
- **Make the promising prototypes safe under load.** Bounded media queues with backpressure, per-session feature reuse, or admission based on an active stream's latency budget. Pick the workload that pays for it. Include churn, cancellation, software fallback, cold misses, p95 and worst-case memory.

For each proposal use a release build, the same checkpoint, the same prompt IDs and media bytes, matched head/cache precision, identical output limits, one excluded warmup per arm, rotated/reversed pairs and held-out shapes. Keep failures and slow runs. Check logits, token IDs, answer validity and audio hashes as applicable. Compare p50/p95 and tail gaps, aggregate throughput and per-user latency, physical peak and sampled p95 footprint, and component energy. Repeat promising results over 15 minutes with AC/Low Power Mode, starting thermal state and observed device power recorded.

### Evidence and follow-up experiments

- [Historical evidence](../evals/m5-air/second-pass/README.md#historical-results-on-the-24-gb-m5-air) covers batched INT8 attention, softmax variants, KV compression and dispatch overlap.
- [Cooperative inputs, BF16 vocabulary selection and streaming audio](../evals/m5-air/second-pass/GREENS.md) includes the measured tradeoffs and replay commands.
- [Block-wise attention and weight entropy](../evals/m5-air/second-pass/blocked/README.md) includes two seed sweeps and code and scale distributions for 153 matrices.
- [Earlier measurements](../evals/m5-air/historical/observations.md) preserve the scale codec results and selected tables from speech, vision, speculative decode, sustained and batching experiments. Some early builds survive only as notes or partial artifacts. The [historical reconstruction](../evals/m5-air/historical/README.md) records exactly what can be verified.
- [Speculative verification](../evals/m5-air/speculation/README.md) includes original per-token timings, IDs and energy observations for all seven suites.

# M5 Air experiment tracker

| # | Idea | Decision | What to check next |
|---|---|---|---|
| 1 | Generalized batched INT8 attention | Keep on M5 for eligible 2–4 row batches | [Results and replay](batch/). Admission still dominates some token gaps. |
| 2 | Controlled thermal profiling and forced-token replay | Queued | Compare identical token histories alongside free generation. |
| 3 | Cooperative-input TensorOps | Keep the staged kernel | [Direct input](GREENS.md#3-direct-cooperative-input) took 1.47–2.05× as long across six comparisons. |
| 4 | Certified BF16 vocabulary selection | Investigate greedy selection | [Filtered BF16](GREENS.md#4-bf16-vocabulary-selection) matched 56/56 winners with lower GPU time than full BF16. A numerical certificate remains open. |
| 5 | Stateful streaming audio input | [Integrated for live input](../../../docs/USAGE.md#live-transcription) | [192 parity checks](GREENS.md#5-streaming-audio-encoding) passed. Less work remained at end of input, with more total work. |
| 6 | SIMD-distributed softmax | Park | Small win through 8K. The 32K screen failed. |
| 7 | Lossless INT8 KV compression | Keep as a memory experiment | Compression varies sharply by layer. Evaluate cold or inactive keys first if memory pressure warrants it. |
| 8 | Adaptive energy-aware scheduling | Deferred by request | No changes or experiments. |
| 9 | Concurrent GPU execution | Park | The small gains depend on dispatch order. Keep the serial default. |
| 10 | GPU-resident media handoff | Queued | Profile the projector-to-embedding copy and synchronization first. |

Earlier experiments include [speculative verification](../speculation/README.md), [attention changes](../attention/README.md), and [tile search](../tile-search/README.md). The [hardware brief](../../../docs/M5-AIR-TUNING-BRIEF.md) covers prior choices across the runtime.

## Results on the 24 GB M5 Air

### 1. Batched INT8 attention

The [new path](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) improved steady decode in 64 of 68 paired trials. Median paired gains ranged from 1.95% to 5.61% across the measured runs. Four requests through the scheduler gained 1.95% on short inputs. With cancellation and queue refill the gain fell to 0.99% and three streams had slightly longer p95 gaps. The next bottleneck to examine there is prompt admission. [Raw runs, parity checks and replay](batch/).

### 3–5. Follow-up experiments

[Methods, results and replay](GREENS.md) cover direct weight unpacking, BF16 vocabulary selection and streaming audio. Run `python3 -B evals/m5-air/second-pass/greens.py` from the checkout root to verify the saved measurements. The earlier [block-wise softmax and weight entropy tests](blocked/) also have a standalone replay. Block size four saved too little at 32K to justify a change.

### Isolated experiments

The three experiments below leave the runtime untouched. All timed Metal samples reported nominal thermal state. The machine started on AC with Low Power Mode off. These are isolated screens. They establish neither full-response speed nor sustained thermal behavior. Timing changes are medians of paired time ratios, with negative values indicating less time.

### 6. SIMD-distributed softmax

[Lanes.swift](Lanes.swift) compiles the current grouped INT8 shader and two variants in safe math mode. Each four-lane subgroup assigns one lane to each query head. The first variant broadcasts only the update factors. The second also keeps the running maximum and denominator distributed until the end. Every lane still accumulates its four output components.

Two seeded input distributions, eight lengths including partial tiles, three variants, 24 rotated and reversed rounds. We reversed length order for the second input. The production pack kernel converts synthetic K/V to INT8. Warmup checks matched every FP32 partial and softmax statistic byte, including tails. Times cover the first dispatch only, averaged over 48 repetitions through 4K and 16 above, with reused buffers. No final reduction, logits or generated text were measured.

| Positions | Factors only A / B | Distributed state A / B | State wins out of 48 |
|---:|---:|---:|---:|
| 4,096 | +1.53% / +1.39% | −4.27% / −4.68% | 46 |
| 8,192 | +1.66% / +1.83% | −5.23% / −5.67% | 47 |
| 16,384 | −0.31% / −0.07% | +2.99% / +2.46% | 8 |
| 32,768 | +0.47% / +0.34% | +0.19% / +0.34% | 17 |

Even at 8K, six times the per-dispatch saving is only 0.027–0.029 ms per token. This extrapolation falls well short of the proposed 0.2 ms threshold. [Input A](lanes-a.csv) · [Input B](lanes-b.csv)

### 7. Lossless key and value compression

[KV.swift](KV.swift) filled real INT8 caches using the three 32,640-token [fixtures](../../long-context/manifest.json) for incident handoff, code review and fiction. All six full-attention layers contributed. [kv.py](kv.py) checked keys and values separately, including their half scales. Only aggregate sizes are saved in [kv.csv](kv.csv). Prefix bytes never go to disk.

| Representation | Key saving | Value saving | Combined saving |
|---|---:|---:|---:|
| Per-head independent symbol estimate | 14.09% | 6.43% | 10.26% |
| Range packing estimate per 32 codes | −0.74% | −1.47% | −1.10% |
| zlib level 1, original page layout | 11.96% | 3.76% | 7.86% |
| zlib level 1, channels grouped across tokens | 15.85% | 4.60% | 10.23% |

Both zlib layouts round-tripped the original bytes, including scales, in independent 64-token chunks. Size includes four bytes per chunk for offset and raw fallback indication. Transposition puts the same channel across 64 positions together. Average encoded payload fell from 213.07 to 191.28 MB. The fifth full-attention layer (CSV ordinal 4, model layer index 18) alone saved 51.43% on keys. That subset accounts for about 9.1 MB of the 21.8 MB average saving. The independent-symbol estimate ignores correlation and metadata. The range estimate includes a width nibble and minimum where needed.

At the historical 122.9 GB/s read probe, 21.8 MB corresponds to about 0.18 ms before any decoding costs, assuming every avoided byte would otherwise have reached DRAM. No streaming GPU codec, active cache replacement, process footprint reduction or speed gain has been demonstrated. A CPU zlib round trip per token would add work. Inactive storage is the more plausible application.

### 9. Independent GPU dispatches

[Overlap.swift](Overlap.swift) uses the production fused gate/up TensorOps shader with real weights from layers 0, 12 and 23, and seeded activations. Pair it with a different layer's single-token down projection or with the grouped INT8 attention stage at 8K/32K. The dispatches have disjoint writable buffers. Compare serial and concurrent compute encoders for identical launch orders in one command buffer. Concurrent mode permits overlap. Timestamps alone cannot establish simultaneous execution.

For each combination, three excluded rounds precede 12 rotated and reversed rounds per layer. All output buffers matched the serial reference byte for byte. Each complete sweep has 1,296 timed pairs of operations, half serial and half concurrent. The second sweep reverses shape, peer and layer order. Wall time includes encoding, submission and wait. Peer 0 in the CSV denotes the down projection.

| Independent operations | Prefill first, wall A / B | Decode first, wall A / B |
|---|---:|---:|
| 128-row prefill + down projection | −3.06% / −3.39% | +11.74% / +10.64% |
| 128-row prefill + 32K attention | −3.51% / −0.39% | +7.45% / +6.02% |
| 256-row prefill + 32K attention | −2.08% / −1.97% | −1.50% / −2.20% |
| 512-row prefill + 32K attention | −1.22% / −1.35% | −1.05% / −1.25% |

The 256-row pair with 32K attention improved in both orders across both sweeps. This evidence covers the completion of two dispatches together. It cannot tell us whether an active user waits longer for a token. Real scheduling would also have to protect buffer lifetimes. [Sweep A](overlap-a.csv) · [Sweep B](overlap-b.csv)

## Check and repeat

From the checkout root, run `python3 -B evals/m5-air/second-pass/score.py` to check recorded coverage and rescore. Run `bash evals/m5-air/second-pass/replay.sh` on the M5 with the existing [evaluation environment](../repro/README.md), local checkpoint and Swift toolchain to collect new results in a separate Scratch directory. The script builds a testable copy of the engine and uses the local working source. Keep the source fixed during a run. No external inference service is needed.

# Feed-forward projections and normalization on the M5 Air

On December 13, 2026 the prepared decoder combined each post-operator normalization and residual addition with the next input normalization. This runs twice at each of the 24 layers of LFM3 Omni, saving 48 dispatches per prediction. One existing scratch slot carries normalized hidden states to the next layer or output head. The [Metal kernel](../../../Sources/MetalEngine/Shaders/lfm3_ops.metal) keeps the FP32 reduction order and separates the two reductions' scratch regions. The [driver](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) limits this to prepared single-token decoding on Apple GPU family 10 with width 2,048 and the required post-FFN gains. The original path handles prefill, batching, diagnostic dumps and unsupported shapes.

## Matched generation

| Cached workload | tok/s before → after | p95 gap in ms | Device GPU mJ/token |
|---|---:|---:|---:|
| [4,096 inputs](4096.jsonl) | 112.17 → 115.45 | 9.18 → 8.83 | 92.11 → 89.91 |
| [32,640 inputs](32640.jsonl) | 92.46 → 95.30 | 11.54 → 10.92 | 117.97 → 117.52 |

The estimated throughput change was +2.92% at 4K (95% interval +2.67 to +3.20%) and +3.07% near 32K (+2.30 to +3.94%). All six prompt/length combinations improved on pooled throughput and p95. At 4K estimated GPU energy fell 2.39% (2.25 to 2.52%). At 32K the estimated saving was 0.38% (−1.65 to +2.32%). That is inconclusive. Mean device GPU power at 32K rose from 10.91 to 11.20 W. No peak-memory or sustained thermal improvement is established.

The experiment used one release build with a switch between the original (0) and fused (1) operations. Both used the existing grouped INT8 attention, NVFP4 head, FP32 sliding cache, greedy generation and default row layout. The M5 Air was on AC with Low Power Mode off. We used the [profile prompts](../profile/) and verified all 12,288 output IDs against earlier per-prompt digests. At 4K we took the last 4,096 input IDs. These development trials measure performance and output stability on repeated inputs. They cannot establish semantic correctness or performance on unseen workloads.

- At each length, one excluded warmup per prompt and arm preceded six pairs at 4K or ten at 32K. Every reply restored mutable state and cursor, consumed the last prompt ID and generated 128 predictions. Timers exclude prefill and restoration. No measured trials were dropped. The shorter trials ended at nominal thermal state. Of the 60 longer trials, 27 ended at nominal and 33 at fair.
- The [shared scorer](../energy/score_energy.py) divides total predictions by summed wall time, pools within-reply gaps rounded to microseconds for nearest-rank p95 and divides device GPU energy deltas by total predictions. Energy includes other apps. The external sampling bracket tracks the Swift timer to within 0.1 ms. Intervals use 5,000 bootstrap draws of consecutive forward/reverse blocks within each prompt. With few blocks, shared thermal state and one laptop, treat them as descriptive.
- A [subsequent 15-minute run](../fused-endurance.json) averaged 71.23 tok/s. The fused build and the earlier native build ran under different conditions. There was no fresh Ollama comparison.

## Isolated tests

[Normalization](normalization.csv) used 24 rotated and reversed rounds of 256 dependent updates, with seeded 2,048-wide FP32 inputs. Median GPU time per update was 7.70 μs for both original dispatches (0), 3.72 μs fused (1) and 3.70 μs with explicit input caching (2). Both the updated hidden vector and the normalized output matched byte for byte. The simpler fused variant went forward.

[Weight layouts](weights.csv) timed all 24 real SwiGLU and down projection pairs in one command buffer per variant, with separate synthetic input vectors per layer. The same packed NVFP4 values, block scales and reduction order were used in each. All intermediate gates and down outputs matched the reference on the warmup. The 32 measured rounds rotated the order every two rounds and reversed it within each pair. One sweep logically reads 24 × 3 × 2,048 × 7,680 × 9/16 = 637,009,920 bytes of packed weights and scales, plus global scales. This is a payload estimate, not a DRAM counter.

| Variant | Median GPU ms per 24-layer sweep |
|---|---:|
| 0. Existing separate buffers | 4.923 |
| 1. Two output rows per SIMD group, FFN only | 4.984 |
| 2. Adjacent gate/up words with adjacent scales | 4.883 |
| 3. Pages of 128 blocks with scales after data | 4.873 |

The fastest layout saved about 0.05 ms in isolation. Repacking time and extra copies were outside timing. Neither new layout was adopted. The [paired-row energy experiment](../energy/) includes the vocabulary head and measures a different workload.

## Verify

The first command rescores the archives without a model. The remaining commands compare both buffers from the release shader with the original two passes on 25 seeded inputs, including repeated accumulation. Run from the project root on the M5.

```sh
python3 -B evals/m5-air/ffn/score.py
swift build -c release --product lfm3-check
out=$(mktemp -d "$HOME/Dump/Scratch/ffn-check.XXXXXXXX")
swiftc -O -swift-version 6 -I .build/release/Modules evals/m5-air/ffn/CheckResidual.swift \
    .build/release/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/check"
"$out/check"
```

## Release verification

Fresh release sessions reproduced all 128 archived predictions for each prompt at 4,096, 7,936 and 32,640 positions. Both FP32 buffers matched on all 25 shader checks. Five evaluation checks and 18 protocol, CLI and loopback checks passed, including the prepared server and CLI cases with paired rows. The updated profile probe's 4K smoke run passed scoring and recorded 246 fused samples among 994 measured split samples. That smoke run overlapped release verification and is excluded from performance estimates.

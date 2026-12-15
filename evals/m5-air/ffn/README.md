# Feed-forward projections and normalization on the M5 Air

On December 13, 2026 the prepared decoder combined each post-operator normalization and residual addition with the next input normalization. This runs twice at each of the 24 layers of LFM3 Omni, saving 48 dispatches per prediction. One existing scratch slot carries normalized hidden states to the next layer or output head. The [Metal kernel](../../../Sources/MetalEngine/Shaders/lfm3_ops.metal) keeps the FP32 reduction order and separates the two reductions' scratch regions. The [driver](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) limits this to prepared single-token decoding on Apple GPU family 10 with width 2,048 and the required post-FFN gains. The original path handles prefill, batching, diagnostic dumps and unsupported shapes.

## SwiGLU during prompt processing

On an M5 Air the [text projection kernel](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) can compute the gate, up projection and packed SwiGLU output in one dispatch. It holds the gate tile in an FP32 cooperative tensor, then reuses the threadgroup weight tile for the up projection. Both matrices retain their original NVFP4 scales, BF16 operands and FP32 accumulation order. The result passes through the same FP32 activation and round-to-nearest-even conversion to BF16 before the down projection. The single-token path is unchanged.

For a 512-token chunk, each discarded FP32 intermediate would occupy 512 × 7,680 × 4 bytes, or 15 MiB. Avoiding the two stores and two reads saves 60 MiB of logical buffer traffic per layer and two dispatches. Across 24 layers that is 1,440 MiB of logical traffic and 48 dispatches. Cache hits and scratch reuse mean neither figure predicts physical memory use or DRAM bandwidth directly.

The 2,048 → 7,680 fast path applies to 97–512 rows on Apple GPU family 10. The [isolated comparison](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/ffn/swiglu.csv) found lower median GPU time in all 15 tested cases in this range, from 2.5% to 8.0%. All four smaller cases were slower with fusion. Other shapes retain the separate projections. Each measurement includes the two projections and activation through the packed input to the down projection. The [check](CheckSwiGLU.swift) uses seeded synthetic inputs, compares every BF16 byte including zero padding, and covers every eligible 32-row bucket. It excludes one warmup pair and alternates order over 12 pairs per size. GPU time per operation is the command-buffer interval divided by three.

### Full model

The comparison uses two local release builds with banded attention, LFM3 Omni, the NVFP4 head and INT8 full-attention cache. Power was connected and Low Power Mode was off. Inputs are repeated development cases. Exact matches establish numerical stability on those inputs. The model can still produce wrong answers.

- [Chunk pairs](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/ffn/swiglu-chunks.csv) alternate two resident workers every 512 tokens, including a final 384-token tail. All 192 last-row score vectors matched the earlier banded-attention digests. The fused arm had lower wall time in 189 pairs. Summed wall time fell 2.21% and summed GPU time fell 2.22%.
- [Boundary checks](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/ffn/swiglu-boundaries.csv) mix short and long appends within each of three independent sessions. They cover both sides of the 96-row cutoff, partial SIMD groups and splitting a 513-token append. All 120 last-row vectors matched across the two builds. First-use compilation and concurrent release verification can affect these timings. Use this run for parity only.
- [Fresh sessions](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/ffn/swiglu-prefill.csv) use an excluded 1,024-token warmup and a new session for each 32,640-token prompt, two orders per prompt, with 128 greedy predictions. Peak memory is the process physical footprint high-water mark in decimal MB. The prompt timer stops before the final input token. First ID includes that token. Decode timing excludes the first prediction.

All 12 replies matched the archived token hashes. Median peak footprint went from 1,680 to 1,621 MB and fell in all six pairs. Prompt processing was faster in four pairs, with a median paired reduction of 1.11%. Five runs ended at nominal thermal state and seven at fair. Median decode rates were 96.60 and 96.09 tokens/s. These runs support a memory saving and a small prefill improvement, with no evidence of faster decoding.

### Replay

Run from the checkout root with the installed checkpoint and [evaluation environment](../../requirements-macos.txt). The isolated check only needs Swift and Metal 4. The [reverse patch](../historical/prefill-swiglu.patch) restores the version immediately before fusion in a temporary copy. Run one GPU workload at a time.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/swiglu.XXXXXXXX")
swiftc -O evals/m5-air/ffn/CheckSwiGLU.swift -o "$out/check"
"$out/check" > "$out/kernel.csv"
a=evals/m5-air/attention
patches="$PWD/evals/m5-air/historical"
mkdir "$out/ref" "$out/after"
cp -R Package.swift Sources "$out/ref/"
(cd "$out/ref/Sources/MetalEngine" && git apply --unidiff-zero "$patches/prefill-swiglu.patch")
for arm in ref after; do
  root="$PWD"
  if [ "$arm" = ref ]; then root="$out/ref"; fi
  swift build --package-path "$root" -c release -j 3 --target MetalEngine -Xswiftc -enable-testing
  b="$root/.build/release"
  cp -R "$b/MetalEngine_MetalEngine.bundle" "$out/$arm/"
  swiftc -O -swift-version 6 -I "$b/Modules" "$a/ChunkPairs.swift" \
    "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/$arm/chunks"
  swiftc -O -swift-version 6 -I "$b/Modules" "$a/LongPrefill.swift" \
    "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/$arm/measure"
done
.venv-ref/bin/python -B "$a/long_prefill.py" "$out" chunks
.venv-ref/bin/python -B "$a/long_prefill.py" "$out" speed
.venv-ref/bin/python -B "$a/long_prefill.py" "$out" boundaries
# Rescore the committed measurements. Fresh trials remain under $out.
python3 -B evals/m5-air/ffn/score.py
```

## Matched generation

| Cached workload | tok/s before → after | p95 gap in ms | Device GPU mJ/token |
|---|---:|---:|---:|
| [4,096 inputs](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/ffn/4096.jsonl) | 112.17 → 115.45 | 9.18 → 8.83 | 92.11 → 89.91 |
| [32,640 inputs](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/ffn/32640.jsonl) | 92.46 → 95.30 | 11.54 → 10.92 | 117.97 → 117.52 |

The estimated throughput change was +2.92% at 4K (95% interval +2.67 to +3.20%) and +3.07% near 32K (+2.30 to +3.94%). All six prompt/length combinations improved on pooled throughput and p95. At 4K estimated GPU energy fell 2.39% (2.25 to 2.52%). At 32K the estimated saving was 0.38% (−1.65 to +2.32%). That is inconclusive. Mean device GPU power at 32K rose from 10.91 to 11.20 W. No peak-memory or sustained thermal improvement is established.

The experiment used one release build with a switch between the original (0) and fused (1) operations. Both used the existing grouped INT8 attention, NVFP4 head, FP32 sliding cache, greedy generation and default row layout. The M5 Air was on AC with Low Power Mode off. We used the [profile prompts](../profile/) and verified all 12,288 output IDs against earlier per-prompt digests. At 4K we took the last 4,096 input IDs. These development trials measure performance and output stability on repeated inputs. They cannot establish semantic correctness or performance on unseen workloads.

- At each length, one excluded warmup per prompt and arm preceded six pairs at 4K or ten at 32K. Every reply restored mutable state and cursor, consumed the last prompt ID and generated 128 predictions. Timers exclude prefill and restoration. No measured trials were dropped. The shorter trials ended at nominal thermal state. Of the 60 longer trials, 27 ended at nominal and 33 at fair.
- The [shared scorer](../energy/score_energy.py) divides total predictions by summed wall time, pools within-reply gaps rounded to microseconds for nearest-rank p95 and divides device GPU energy deltas by total predictions. Energy includes other apps. The external sampling bracket tracks the Swift timer to within 0.1 ms. Intervals use 5,000 bootstrap draws of consecutive forward/reverse blocks within each prompt. With few blocks, shared thermal state and one laptop, treat them as descriptive.

## Isolated tests

[Normalization](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/ffn/normalization.csv) used 24 rotated and reversed rounds of 256 dependent updates, with seeded 2,048-wide FP32 inputs. Median GPU time per update was 7.70 μs for both original dispatches (0), 3.72 μs fused (1) and 3.70 μs with explicit input caching (2). Both the updated hidden vector and the normalized output matched byte for byte. The simpler fused variant went forward.

[Weight layouts](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/ffn/weights.csv) timed all 24 real SwiGLU and down projection pairs in one command buffer per variant, with separate synthetic input vectors per layer. The same packed NVFP4 values, block scales and reduction order were used in each. All intermediate gates and down outputs matched the reference on the warmup. The 32 measured rounds rotated the order every two rounds and reversed it within each pair. One sweep logically reads 24 × 3 × 2,048 × 7,680 × 9/16 = 637,009,920 bytes of packed weights and scales, plus global scales. This is a payload estimate, not a DRAM counter.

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

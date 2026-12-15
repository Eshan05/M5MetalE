# NVFP4 prefill on the M5 Air

[GPU search](Search.swift) · [Full-model comparison](paired.py) · [Scorer](score.py) · [Replay](replay.sh)

**Experiment only.** The engine keeps the original single-buffer schedule. The measured gains affected a few prompt sizes and left full 512-token chunks and single-token decoding unchanged. The search and all candidate kernels remain available for replay.

The 24-layer LFM3 Omni feed-forward block expands 2,048 components to 7,680 with a fused gate and up projection, then projects back to 2,048. The two directions prefer different GPU schedules. The [experimental schedule](final.patch) chooses by matrix dimensions and hardware at dispatch time. The search runs offline.

## Kernel search

A single-buffer threadgroup fills one block of BF16 weights from NVFP4, waits for all writers, multiplies and waits for all readers. The [double-buffer variant](double.patch) fills slot zero first. Each iteration uses one slot for TensorOps and the other for unpacking. A single barrier makes the next slot visible and protects reuse of the previous slot. All lanes participate in unpacking and barriers, including lanes outside a partial row group. This permits overlap. GPU timestamps alone cannot establish simultaneous execution.

In the CSVs, `32x32x256g7b1` means 32 query rows, 32 output columns, 256 reduction elements per tile, seven SIMD groups per threadgroup, and two weight buffers with multiplication issued before the next unpack. Suffix `b2` reverses issue order. Suffix `b0` uses one buffer. The 32 × 256 BF16 weight tile occupies 16 KiB, so two consume the M5's 32 KiB threadgroup limit. No second global weight copy is allocated.

- [Initial sweep](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/tile-search/initial.csv) varies row and column widths, K depth, SIMD group count and issue order for 127, 247 and 512 tokens. All are padded to multiples of 32. [Wider sweep](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/tile-search/extended.csv) adds 64 columns or depth 512 and repeats the baseline geometry.
- [Intermediate shapes](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/tile-search/tails.csv) cover the remaining 32-row buckets from 160 through 480. They include partially occupied threadgroups where the kernel guards the last tile.
- Each screen uses actual layer 0 weights and seeded BF16 activations with zero tail padding. One excluded warmup precedes four measurements. The fastest two configurations per issue order and matched controls advance to 18 rounds across layers 5, 12 and 23 with distinct seeded inputs. Trials rotate and reverse the order. Each sample times one command buffer with one dispatch. Buffer initialization and byte comparison are outside GPU time.
- The control is the original M5 schedule. The entire packed BF16 gate output or FP32 down output, including padded rows, must match. The scorer checks 11,822 timed dispatches across 1,880 distinct combinations of projection, input length and tile. The development search reuses buffers and may benefit from resident weights.

## Full model

Two independent warm release processes take turns on one GPU, resetting the session for each pretokenized prompt. The driver uses three distinct prompt prefixes from the [long-context fixtures](../../long-context/manifest.json). Each length gets an excluded warmup per process. First arm alternates across repetitions of each case. The timer spans the model forward call including the output head. It excludes model loading, session allocation, tokenization and subsequent generation. Each paired sample requires matching session length and SHA-256 of all 128,000 final-row FP32 scores.

1. [Two-group experiment](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/tile-search/paired.csv) changes only the 256-row down projection from four SIMD groups to two. Across 144 affected pairs, wall time fell 0.64% at the median. The 48 neighboring controls fell 0.22%.
2. [Selective double buffering](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/tile-search/select.csv) improved several sizes but slowed the 288-row bucket in 35 of 36 pairs, with a median wall increase of 1.04%. This bucket stays single-buffered.
3. [Final comparison](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/tile-search/final.csv) covers 25 input lengths, three prompt families and six rounds. The model uses the NVFP4 head and INT8 full-attention cache. The computer was on AC with Low Power Mode off. These trials measure warm prefill on one 24 GB Apple M5 MacBook Air. They do not measure cold compilation, sustained decode, memory footprint or energy efficiency.

### Final measurements

Among the 306 pairs whose dispatch changed, 258 favored the new build. Median paired wall time fell 1.93% and GPU time fell 2.06%. The other 144 pairs had a median wall reduction of 0.07%. Each pair contributes equally. This test mix does not estimate a production workload distribution.

| Padded rows | Tested input lengths | Schedule for the 7,680 → 2,048 projection | Median paired wall reduction | Median ms saved |
|---:|---|---|---:|---:|
| 256 | 225, 256 | Single buffer, 2 groups | 0.42% | 0.37 |
| 320 | 289, 308, 320 | Double buffer, 5 groups | 0.19% | 0.21 |
| 352 | 321, 336, 352 | Double buffer, 6 groups | 2.36% | 3.07 |
| 416 | 385, 397, 416 | Double buffer, 7 groups | 5.39% | 8.68 |
| 448 | 417, 439, 448 | Double buffer, 7 groups | 1.33% | 2.09 |
| 480 | 449, 467, 480 | Double buffer, 5 groups | 2.42% | 4.43 |

The smallest changes are comparable to variation in individual control buckets. Full 512-token chunks, single-token generation and all other matrix dimensions retain their prior schedules. The kernel timings include changes to grouping and tile geometry as well as buffering. In particular, the 416-row down projection used the same tile and group count for both arms. Its isolated GPU time fell 26.78% in the confirmation rounds.

All 450 final pairs matched. A [separate session check](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/tile-search/boundaries.csv) compared the full last-row scores after each of 40 consecutive appends in three sessions. All 120 digests matched through 9,357 input tokens per session. The checks exercise this checkpoint and these inputs only.

## Replay

Run from the repository root with the installed checkpoint and the [evaluation environment](../../requirements-macos.txt). The script builds independent copies in Scratch and prints their directory. The [runtime source](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift) provides the control. Separate copies receive the [two-group](down.patch), [double-buffer](double.patch) and [final candidate](final.patch) patches. The [288-row experiment](select.patch) applies on top of the final candidate. Run only one GPU benchmark at a time.

```sh
python3 -B evals/m5-air/tile-search/score.py
bash evals/m5-air/tile-search/replay.sh
```

# M5 grouped INT8 decode feasibility check

Apple M5 Air on AC, Low Power Mode off. All recorded thermal states were nominal. Isolated probes using the [grouped kernel](../../../../Sources/MetalEngine/Shaders/lfm3_gqa.metal). Safe math, same grouped INT8 shader entry point, four query heads per KV head, 128 threads, one new inner loop per alternative. The branch version skips rescaling if the maximum stays unchanged. Block versions hold B × 4 scores, rescale once per block, then load values and sum in position order. Each SIMD group visits every fourth position. Incomplete blocks use the original recurrence. The 4,096 case uses the engine's normal 64-position split, the others use 512.

Two seeded synthetic Q/K/V sets with different amplitudes, the second reversing length order. Real packing kernel. Warm four dispatches per variant and length for partial and statistic comparisons. Time 24 rotated/reversed rounds of six variants per length per seed. Each sample is GPU command duration divided by 16 dispatches (48 at 4K). Buffer reuse may affect cache. No final cross-split reduction, model logits, generated IDs, task checks, power or sustained measurements. Compare first-stage times only. The 32,643 case exercises the tail. Neither branch nor block results are byte-identical to the baseline. Maximum absolute difference across the partial numerators and softmax statistics is 5.73e-6 or less.

| Positions | Median paired time change for block 4, first seed | Second seed |
|---|---:|---:|
| 4096 | −6.60% | −7.00% |
| 8192 | −17.23% | −17.38% |
| 16384 | −5.23% | −6.06% |
| 32643 | −1.51% | −2.13% |
| 32768 | −1.46% | −2.07% |

At 32K the control and block-4 median dispatch times were 279.91 → 275.82 µs and 279.16 → 273.55 µs. The four-position candidate won 44/48 pairs. Six times the differences in medians suggest 0.025–0.034 ms per prediction, assuming unchanged dispatch cost in the full model. Required saving from 92.73 tok/s to 100 is 0.784 ms. Conditional rescaling, blocks of 2, 8 and 16 all lost on median paired time at 32K. Insufficient evidence to change the engine.

Run `python3 -B score.py first.csv second.csv` here for time, median paired percentage change, wins, maximum absolute difference, count of nonidentical FP32 values. From the repo root run `bash evals/m5-air/second-pass/blocked/replay.sh` with the local model. It generates the six shaders in a new temporary directory under Scratch, then runs both seeds and the entropy analysis.

## Entropy screen

entropy.py reads the installed NVFP4 text layer tensors. For each matrix separately compute the ideal zero-order size from the empirical single-code distribution of the E2M1 nibbles and separately of E4M3 scale bytes. Excludes the runtime quantized vocabulary head, global scales, other data, indexing, padding, codebooks and decompression. No checkpoint contents are copied. See per-matrix.json for the counts and entropies.

153 matrices total 824,776,704 bytes of codes plus block scales. Ideal savings of 18.52 MB from the FP4 codes alone, 49.58 MB from scales, 68.11 MB combined. Subset of 72 FFN matrices saves 14.52 + 38.62 = 53.15 MB before overhead. This estimate applies only to independent symbol coding. Correlation-aware schemes have different limits. No DRAM bandwidth or speedup is measured by this screen.

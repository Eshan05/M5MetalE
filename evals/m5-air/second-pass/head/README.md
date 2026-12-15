# Greedy NVFP4 output projection

Keep the default. The best fused kernel was within 0.31% of the standard three-dispatch sequence on this screen. That is roughly 3–4 microseconds per token at the head, too small to justify an extra production path. These times exclude the rest of the model.

On a 24 GB M5 Air with AC power and nominal thermal state, [Head.swift](Head.swift) used the local LFM3 Omni checkpoint, standard unpacking, safe math, and 128,000 × 2,048 NVFP4 weights. Capture four successive normalized inputs from each of seven fixtures. Use ordinary suppression, no suppression, an explicitly blocked ordinary winner on the same input, then ordinary suppression again. Each fixture advances along the ordinary greedy path regardless of the mask tested. A separate all-zero activation with IDs 0–5 blocked checks the lowest allowed ID wins a tie.

Production projection, 1,024-logit tiles and final reduction are the separate control. [Fused selection](winner.metal) computes a local maximum with the same FP32 dot and scale order, then reduces the partials in one threadgroup. At one row per SIMD the fused kernel uses four SIMD groups per threadgroup to reduce the number of partials. The two- and four-row pairs keep a single SIMD per group, isolating the effect of fusion at those layouts. Four rows here uses the standard unpacker, independent of the runtime's four-row paired unpack option.

| Rows per SIMD | Separate GPU µs | Fused GPU µs | Paired change vs same rows | Fused vs standard one-row | Faster than standard |
|---:|---:|---:|---:|---:|---:|
| 1 | 1113.91 | 1112.65 | −0.31% | −0.31% | 34/56 |
| 2 | 1131.99 | 1145.85 | +0.98% | +2.66% | 7/56 |
| 4 | 1133.73 | 1125.70 | −1.12% | +0.63% | 10/56 |

[Recorded samples](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/head/head.csv) use positive arm IDs for separate and negative for fused. After one excluded warmup per arm and input, two orders rotate then reverse, with eight executions in each timed GPU command buffer. Columns show medians and median paired time changes. All 336 values matched the reference winning token and score bits for their input. No claim about end-to-end speed, energy, sampling, or sustained performance.

From checkout root, run `python3 -B evals/m5-air/second-pass/head/score.py` to verify the archive or `bash evals/m5-air/second-pass/head/replay.sh` to repeat locally with the same checkpoint. The replay builds outside the checkout.

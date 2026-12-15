# GPU energy per generated token at 32K

On the M5 Air, pairing output rows saved an estimated **7.95% GPU energy per token** over two prompts and **6.29%** in a separate longer check. Throughput varied. The feature is opt-in for `./metal chat --paired-rows` and the same flag works with `run`, `serve` and `bench`. Omit the flag to use the original layout. The flag requires Apple GPU family 10. The measurements below used the default NVFP4 head. With a BF16 head only the eligible feed-forward layers change.

| Workload | Pairs | GPU mJ/token, original → paired | tok/s, original → paired | p95 gap in ms, original → paired |
|---|---:|---:|---:|---:|
| Code review | 16 | 69.05 → 65.99 | 64.09 → 68.10 | 19.90 → 17.94 |
| Fiction analysis | 16 | 72.68 → 64.47 | 64.25 → 61.81 | 20.05 → 21.25 |
| Both prompts pooled | 32 | 70.86 → 65.23 | 64.17 → 64.80 | 20.02 → 19.91 |
| Fiction analysis, separate run | 64 | 71.30 → 66.81 | 64.55 → 67.14 | 20.33 → 19.30 |

The pooled 95% interval for GPU energy saved was 6.05–9.79%. The interval for throughput change was −4.00% to +6.01%. The longer run gave savings of 5.04–7.73% and throughput changes of +0.48% to +7.46%. In the longer run each successive 16-pair block used less GPU energy per token with paired rows. The first such block saw p95 worsen from 18.16 to 19.46 ms. Device DRAM energy was almost unchanged in both comparisons.

The default required matching IDs, credible GPU savings, at most 1% pooled throughput loss, no systematic prompt regression and no p95 regression over 3%. The first fiction comparison missed the latency threshold by rising about 6%. The longer run reversed the speed and latency findings. The GPU energy result is more consistent than the timing result.

The two main comparisons stayed at macOS thermal state fair. The longer run covered 249 seconds of measured generation. The largest absolute difference between the external handshake timer and Swift wall time was 0.18 ms in confirmation and 11.46 ms in the longer check. We kept those observations. No evidence here establishes reduced temperature or a higher sustained clock.

## How to check the results

From the project root, run `python3 -B evals/m5-air/energy/score_energy.py`. The standard-library scorer checks that every planned trial is present exactly once, compares the recorded ID digests to the [32K reference](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/profile/rows.jsonl), and computes the tables and intervals. The archives store one line per measured reply, including the 127 gaps rounded to microseconds. The digest is SHA-256 of the compact JSON array of output IDs. The full local logs retain the IDs. Rescoring does not run the model. A short `./metal bench --paired-rows` is a functional check and does not reproduce this energy experiment.

## Design

On December 13, 2026, the M5 Air used AC power with Low Power Mode off. One release experiment build selected kernel layouts in the same process. The model, quantization and prompt IDs stayed fixed. One greedy request at a time used an NVFP4 output head, INT8 full-attention KV and FP32 sliding KV. Each replay restored the cached 32,639-token prefix and mutable session state, then consumed the final prompt token and emitted 128 IDs. Time and energy cover that generation only. Loading, prefill, restoring buffers and one warmup per layout per prompt are excluded.

- [Screen](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/energy/screen.jsonl) ran eight rounds on incident handoff. Layout 0 is the original. Layout 1 pairs rows for the vocabulary and feed-forward down projections. Layouts 2 and 6 change the SwiGLU threadgroup from four SIMD groups to eight or one. Layout 4 computes two SwiGLU rows per SIMD group. Layout 5 combines 1 and 4 and reuses input activations without changing the weight format.
- [Confirmation](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/energy/confirm.jsonl) compared 0 and 5 in 16 pairs on code review, then 16 on fiction analysis. Both cases were excluded from the screen.
- [Longer check](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/energy/endurance.jsonl) ran 64 new pairs on fiction after the first comparison showed a slowdown. It stays separate since that prompt was selected after seeing the data. The 16,384 generated tokens repeat the same answer. This checks run variability on a warm laptop, not generalization or long continuous generation.

Each two-round block uses a rotated layout order followed by its reverse. All measured samples count. Throughput is total predictions divided by Swift elapsed time. The p95 gap is the nearest rank over all within-reply gaps. The 95% intervals use 5,000 bootstrap draws of consecutive forward/reverse blocks within each prompt, preserving prompt counts. Neighboring blocks can share heat and other desktop load, so these intervals are descriptive.

The device GPU energy channel in IOReport was sampled around each reply using a process handshake. GPU mJ per token divides summed counter deltas by predictions. Mean GPU watts use the meter duration. DRAM energy is a separate device estimate. The duplicate GPU nJ channel is ignored. Other apps can contribute. Process peak is a cumulative high-water mark shared between layouts. These measurements cannot isolate process energy, total battery life, thermal causality or memory savings. No power policy changed and Ollama was not rerun.

## Release checks

All 232 measured replays matched the reference output digests, covering 29,696 generated IDs across three distinct prompts. Separately, a fresh release build with paired rows enabled reproduced all 128 IDs on each of those three prompts starting from an empty session. Ten activation vectors for each of the first-layer SwiGLU, first-layer down and output-head projections produced byte-identical FP32 buffers with the original and paired shaders on real weights. These checks cover the chosen cases. They cannot establish accuracy on arbitrary prompts.

The baseline CLI, protocol and local server tests passed, plus the six prepared-server and CLI cases repeated with the flag enabled. Five offline evaluation checks passed. The release worker selects its output and down pipelines once at load time. The experiment build selected them at runtime to switch layouts in the same session. The timing results above come from that experiment.

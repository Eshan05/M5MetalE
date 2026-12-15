# Native Metal 4 submission on the M5 Air

**Keep the existing queue for now.** Metal 4 shortened the intervals between GPU command buffers, but CPU encoding took longer. Paired median decode time fell 0.44% at 4K and 0.58% near 32K. That is a small gain for an additional backend. The prototype is available for the combined GPU-resident experiment.

| Prompt tokens | Queue | Pooled tok/s | Wall µs/token | Encode µs/token | Submit µs/token | GPU µs/token | GPU gap µs | p95 gap ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | Current | 114.74 | 8,732 | 144 | 7.1 | 8,436 | 295 | 8.82 |
| 4,096 | Metal 4 | 115.34 | 8,678 | 184 | 8.4 | 8,449 | 226 | 8.73 |
| 4,096 | Current with callback | 114.42 | 8,722 | 144 | 7.8 | 8,424 | 297 | 8.86 |
| 32,640 | Current | 97.11 | 10,292 | 145 | 7.3 | 9,995 | 296 | 10.40 |
| 32,640 | Metal 4 | 97.66 | 10,228 | 183 | 8.7 | 9,984 | 240 | 10.30 |
| 32,640 | Current with callback | 97.19 | 10,265 | 144 | 7.7 | 9,964 | 297 | 10.33 |

Metal 4 beat the current wall time in 12/12 pairs at 4K and 11/12 at 32K. Per-reply p95 token gaps improved in 9/12 and 8/12 respectively. The worst individual 32K p95 rose from 10.67 to 11.30 ms. Switching the existing queue to a completion callback alone left its median GPU gap near 297 µs at both lengths.

## What changed

- Arm 0 uses the ordinary Metal command queue and waits for completion.
- Arm 1 uses [Metal 4](https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api) with two reusable allocator, command buffer, argument table and constant-buffer slots. An explicit device-visibility barrier separates dispatches. A queue residency set holds buffers for a single fixture. A [commit feedback handler](https://developer.apple.com/documentation/metal/mtl4commitfeedback) reports timing and errors.
- Arm 2 uses the existing queue with a completed handler and the same semaphore handoff as arm 1. This controls for changing how the host waits.

The [adapter](adapter.patch) instruments the prepared single-stream loop in a disposable copy. [Queue.swift](Queue.swift) reuses the same compute pipelines, buffers, constants and dispatch geometry. All arms prepare the next step during GPU execution and wait for completion before passing the token through the CPU. Only the experimental build targets macOS 26. The fixture-scoped residency cache and instrumentation are benchmark code.

## Measurement

24 GB M5 MacBook Air, macOS 26.6, Swift 6.3.3 release, AC power, Low Power Mode off. Every reply started at nominal thermal state. Same local LFM3 Omni checkpoint, standard NVFP4 head, INT8 full-attention cache, ordinary suppression. No new kernels or changes to precision.

[Measure.swift](Measure.swift) uses the final 4,096 or 32,640 IDs of each code-review and fiction prompt including its scripted turn. Prefill ends one ID before the first timed prediction. Restore the cursor, convolution history and sliding KV outside the timer. Full-attention KV appends beyond the restored prefix. Warm up each arm once per case, then run all six order permutations. Generate 64 greedy predictions each time with early stopping disabled. All three arms match the reference SHA-256 digests for the 64 IDs and all 128,000 finite FP32 logits after consuming the final ID on the ordinary queue. This checks generated sequences and resumed state on the tested prompts.

- Pooled speed divides total timed predictions by total elapsed decode time. Other columns are medians of 12 per-reply summaries for each length and arm. Paired percentages use the median time ratio within matching fixture and round.
- Encode and submit measure elapsed host time, including dispatch preparation and queue submission respectively. CPU encoding overlaps GPU work. GPU duration and the interval from one GPU end to the next GPU start use the driver timestamps. The gap is specific to this stream. It cannot establish whole-device idleness.
- Wall time includes input setup and callbacks, excluding prefill, state restoration and follow-up validation. Token p95 is the nearest rank over 63 callback intervals per reply. These short runs do not measure sustained throughput, power, answer quality, or time to first text.

## Reproduce

[Measurements](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/submit/submit.csv) · [Scorer](score.py) · [Replay](replay.sh)

From checkout root, use `python3 -B evals/m5-air/second-pass/submit/score.py` for archived validation. Use `bash evals/m5-air/second-pass/submit/replay.sh` to run on the M5 with the local checkpoint. The full benchmark suite runs this probe and tracks its timings alongside the other experiments.

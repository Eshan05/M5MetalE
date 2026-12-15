# GPU token handoff on the M5 Air

The current queue with GPU token handoff won all 32 short paired comparisons. The [Metal 4 adapter](../submit/) added no further gain. This probe runs in a disposable build and leaves the shipping decoder unchanged.

## Fixed-length decode

| Prompt tokens | Queue | Next token supplied by | Pooled tok/s | Median µs/token | GPU gap µs | Median p95 gap ms |
|---:|---|---|---:|---:|---:|---:|
| 4,096 | Current | CPU | 114.33 | 8,736 | 294.4 | 8.80 |
| 4,096 | Metal 4 | CPU | 114.75 | 8,693 | 226.5 | 8.74 |
| 4,096 | Current | GPU | **118.18** | **8,444** | 0.3 | **8.49** |
| 4,096 | Metal 4 | GPU | 117.93 | 8,470 | 0.4 | 8.50 |
| 32,640 | Current | CPU | 96.71 | 10,351 | 303.9 | 10.56 |
| 32,640 | Metal 4 | CPU | 96.26 | 10,297 | 241.8 | 10.60 |
| 32,640 | Current | GPU | **99.56** | **10,023** | 0.3 | **10.30** |
| 32,640 | Metal 4 | GPU | 99.09 | 10,049 | 0.5 | 10.41 |

On the existing queue, paired median wall time fell 3.30% at 4K and 2.88% near 32K. Callback p95 improved in 14 of 16 pairs at each length. Seven of the 16 queued 32K replies reached 100 tok/s. All trials began at nominal thermal state.

[Measure.swift](Measure.swift) uses the code-review and fiction fixtures, a 64-token greedy continuation, the NVFP4 head, INT8 full-attention cache, fixed suppression and no stop IDs during timing. Each arm gets one excluded warmup per fixture and length, then eight rounds in balanced order. Prefill, restoring the prefix and checking the next logits happen outside the timer. Timing includes setup, extra history allocation and all callbacks. All 144 runs including warmups matched the archived [submission controls](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/submit/submit.csv) for generated IDs and all 128,000 resumed FP32 logits. This tests engine fidelity on the selected prompts.

The [raw trials](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/resident/resident.csv) use arms 0–3 in table order within each length. Pooled rate divides total generated IDs by total timed seconds. Other columns use medians across 16 replies per arm and length. GPU gap is the mean interval from GPU end to the next GPU start per reply, from command timestamps on this stream. Callback p95 uses nearest rank over the 63 inter-token intervals per reply. Paired changes use the median of within-round time ratios.

## 15-minute 32K comparison

**Keep the current decoder.** The best short-run candidate gained 0.95% in pooled throughput over 250 paired replies. In the last five minutes, throughput converged and p95 gaps widened by 0.57 ms. Combined energy per token fell 0.66% overall and was essentially tied at the end. The extra early-exit delay and the [previous negative result](../../energy/fused.md) weigh against changing the default.

| Time | Default tok/s | GPU handoff tok/s | Default p95 ms | GPU handoff p95 ms | Default GPU mJ/token | Handoff GPU mJ/token |
|---|---:|---:|---:|---:|---:|---:|
| First 5 min | 82.13 | 83.33 | 14.25 | 14.06 | 85.57 | 83.77 |
| Middle 5 min | 67.81 | 68.72 | 17.16 | 16.76 | 66.97 | 66.12 |
| Final 5 min | 61.98 | 62.01 | 18.36 | 18.93 | 63.10 | 61.96 |
| Entire run | 70.65 | 71.32 | 17.44 | 17.08 | 73.06 | 71.75 |

[Soak.swift](Soak.swift) replays the separate incident-handoff prompt at 32,640 IDs. The [driver](soak.py) alternates arm order each pair on the current queue. After one excluded warmup per arm, both paths shared 904 seconds of load. Each arm produced 32,000 timed IDs across 250 complete replies. Every reply matched the [archived 128 IDs](../../../long-context/results/q8.jsonl). The queued path took less time in 171 pairs. Both arms started 10 replies at nominal and 240 at fair thermal state. Power source was AC and Low Power Mode was off at the start and finish.

Throughput includes all 128 predictions and excludes prefix restore. P95 pools 127 callback intervals per reply. Five-minute bins use reply start time. The final bin includes the last complete pair. This is one interleaved session on a repeated prompt. It measures the two paths at similar operating points and cannot predict the thermal trajectory of either path running alone.

[Per-reply records](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/resident/soak.csv.gz) include gaps in microseconds and estimated component energy in mJ from device-wide IOReport counters. The meter includes prefix restore and the driver handshake. CPU clusters, GPU and DRAM together used 124.57 versus 123.75 mJ/token. Background activity contributes to those readings. Post-reply p95 physical footprint was 1,603.41 versus 1,604.04 MB, with a shared process high-water mark of 1,604.68 MB. Independent peak memory was not measured.

## Stop, cancellation and resume

[Resident.swift](Resident.swift) keeps one successor in flight. [The adapter](resident.patch) feeds the winning index to embedding lookup on the GPU. Two winner buffers and alternating convolution histories preserve the last accepted state. The Metal 4 variant inserts a queue barrier before consuming the prior step. The host still submits commands, checks stopping conditions and streams each token.

A stop or thrown callback waits for the extra step to finish, then rolls back the convolution history. The next append overwrites the unused KV entry. A capacity check requires enough sliding-cache space to leave the visible window intact. In the current queue, the median interval from the final callback to return for an early exit increased from **0.023 to 9.87 ms** near 32K. A request ending at the length limit has no extra step.

[108 checks](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/resident/boundaries.csv) cover 255, 2,048 and 32,640 input IDs, four arms and nine cases. These include empty and one-token limits, first and later stop IDs, thrown callbacks at four positions, and a full cache. Every callback checks the public session length. After early exits, a forced alternative ID tests whether stale KV or convolution data affects resumed logits. At capacity the harness compares the convolution bytes directly. These are synchronous callback cancellations.

## Reproduce

Run from the checkout root on the 24 GB M5 Air with macOS 26, Swift 6.3 and the local LFM3 Omni checkpoint. The measurement machine ran macOS 26.6 and Swift 6.3.3 on AC with Low Power Mode off.

~~~sh
dir=evals/m5-air/second-pass/resident
python3 -B "$dir/score.py"
python3 -B "$dir/score_soak.py"
bash "$dir/replay.sh"
~~~

The first two commands rescore saved data. The [replay](replay.sh) builds the release target in Scratch, verifies the boundary cases, runs the four-arm screen and then the 15-minute comparison. The full historical suite repeats the experiment. A changed token digest, failed state check or incomplete run fails the suite. Timing changes are advisory.

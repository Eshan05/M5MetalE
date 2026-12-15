# What costs time on the M5 Air

On 2026-12-12 the single-stream decoder spent about **48% of sampled 32K GPU time in the feed-forward layers**. Full-context attention accounted for **95% of the increase** in reconstructed time from 4K to 32K. Different work dominates the total and the slowdown.

The archived timings precede [grouped attention](../attention/) and [feed-forward normalization fusion](../ffn/). The replay probe follows the current checkout. The first input normalization is attributed to layer zero and each fused post-FFN operation to its source layer.

## Prepared decode

M5 Air, 24 GB, 10 GPU cores, AC, Low Power Mode off. One request, NVFP4 output head, INT8 full attention cache, FP32 sliding cache. All 72 measured replies had nominal thermal state at completion. Each rate includes the first prediction and excludes initial prefill and state restore. Timings are pooled over equal-length replies.

| Control or estimate | 4,096 input tokens | 32,640 input tokens |
|---|---:|---:|
| Probes off, wall tok/s | 104.62 | 91.45 |
| Probes off, GPU ms/token | 9.2645 | 10.6231 |
| Whole-layer probes, GPU ms/token | 9.2008 | 10.5252 |
| Split probes, GPU ms/token | 9.1709 | 10.6624 |
| Estimated feed-forward up and down, ms | 5.168 | 5.207 |
| Full attention including reduction | 0.498 | 1.934 |
| Vocabulary projection | 1.156 | 1.164 |
| Normalization | 0.784 | 0.793 |
| Other sampled work including sliding attention | 1.773 | 1.798 |
| Sum of split estimates, ms | 9.379 | 10.896 |

The three [archived inputs](../../long-context/manifest.json) are incident handoff, code review and fiction analysis. The 4K performance control keeps only the end of each input, so content also changes. We prefetched all but the final prompt ID, restored mutable rolling state and the cache cursor before each replay, then generated 128 greedy tokens. One warmup per mode and case preceded four rounds with reversed order within pairs. All three modes produced identical IDs within each input. The 32K hashes also matched [the earlier run](../decode.jsonl). This checks output stability on these cases. It says nothing about answer quality on unseen prompts.

The [Metal timestamp probe](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers) rotates through 24 layers and the output stage, one slot per prediction. Each slot receives at least five visits per reply. For each slot we average its sampled costs, then add slots. The split mode isolates operations in separate encoders. Embedding lookup precedes the measured slots. All 32,832 measured durations were valid. The whole-layer reconstruction differed from its command timings by under 0.5%. The split reconstruction exceeded its command timings by 2.3% and 2.2%. Use the estimates to rank work. Use wall time for speed claims.

## 32K profile after fusion under load

A [second profile](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/profile/fused-32k.jsonl) on December 13 used the fused build after the endurance and dispatch experiments. It used the same 32,640-token fiction prompt. The machine reported fair thermal state after all 18 measured replies. This separate profile describes where GPU time went. The device state varied even with the same thermal label.

The repository probe ran one warmup per mode then six measured rounds, rotating order every two rounds and reversing every second round. All 128 predictions per reply matched the saved digest. The scorer validated 6,732 measured timestamps and coverage of all 25 slots. The uninstrumented mode averaged 79.96 tok/s and 12.16 GPU ms/token. Whole-layer estimates summed to 13.47 ms versus 13.35 measured. Split estimates summed to 12.76 ms versus 12.62 measured. Use the split sum as the denominator for the following shares.

| Work | GPU ms/token | Share |
|---|---:|---:|
| Feed-forward up, gate and down | 5.89 | 46.2% |
| Full attention and reduction | 2.79 | 21.9% |
| Vocabulary projection | 1.27 | 10.0% |
| Other projections, normalization and remaining operations | 2.80 | 21.9% |

To inspect the archived means from this directory, run
`python3 -B -c 'import json, score; score.report(list(map(json.loads, open("fused-32k.jsonl"))))'`.

### Bandwidth control

A 256 MiB checksum read measured 122.9 GB/s median useful throughput over nine probes. Packed feed-forward bytes divided by measured time give about 122 GB/s of logical throughput. Device-wide read histograms underestimated the synthetic read and include unrelated activity. These comparisons cannot establish physical DRAM saturation, cache misses or occupancy.

## Replay the decode profile

The [72 compact rows](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/profile/rows.jsonl) hold seconds for wall and GPU times, MB for cumulative process peak and milliseconds for stage estimates. Run from the repository root. The first command reads the archive only. Replay requires the pinned local checkpoint and M5 Metal timestamp counters. It patches a temporary copy of the library, builds it with Command Line Tools and discards the build. Pick a new output directory in an existing parent. Pass `--smoke` to both replay and scoring for just one 4K case and one measured round.

```sh
python3 -B evals/m5-air/profile/score.py
out="$HOME/Dump/Scratch/metal-profile-$(date +%Y%m%d-%H%M%S)"
python3 -B evals/m5-air/profile/replay.py "$out"
python3 -B evals/m5-air/profile/score.py "$out"
```

The patch targets this source layout and can fail if the decoder changes. The score step rejects invalid durations, missing coverage, changed IDs and missing or duplicated runs. Keep raw `profile.jsonl` for investigation. The compact `scored.jsonl` omits warmups. The batch, media and bandwidth checks were separate development runs.

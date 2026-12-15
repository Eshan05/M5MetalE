# Final text layer during prefill

**Promising at 4K. Keep experimental.** This screen isolates the last convolution layer against the engine's existing internal chunking. Both arms already skip intermediate vocabulary predictions. The [prototype](last-layer.patch) only modifies a disposable build.

| Input tokens | Prompt pairs | Control median | Candidate median | Median paired wall time change | Candidate faster |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 8 | 1,173.79 ms | 1,127.28 ms | −3.82% | 8/8 |
| 32,640 | 4 | 15,179.32 ms | 14,414.48 ms | −2.43% | 3/4 |

The 4K savings ranged from 3.74% to 4.13%. Long pairs varied from a 5.61% saving to a 1.58% regression. Both arms completed the first long round at nominal thermal state and the second at fair. Treat 32K as unresolved. Median paired changes compare each input and round separately, so they can differ from the ratio of column medians.

## Why the last layer is special

All preceding layers still see all rows. Only the final row supplies the next prediction, while future calls also need the last convolution's rolling history. On text chunks longer than 32 rows, run that layer on the last 32 rows. For intermediate chunks, only update its history. For the final chunk, complete the layer and copy the tile back before projecting the last row. Short chunks and calls needing complete intermediate outputs stay on the ordinary path. This depends on a short convolution as the last sequence operator. A final attention layer would need its full new KV state.

## Measurement and checks

[Driver](Tail.swift) · [Raw timings and SHA-256 digests](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/tail/tail.csv) · [Scorer](score.py)

Release build on the 24 GB M5 Air, AC power, warmed LFM3 Omni, NVFP4 head, INT8 full-attention cache. Arm 0 uses ordinary `forward`. Arm 1 enables the experimental tile. Time starts with prompt IDs and an empty session, ending with full logits. New session per sample. Each fixture runs twice with reversed order. Four 4K prompts and two 32K prompts were held out of the earlier timing screen. Rounds −1 and −2 are warmup and boundary checks. Exclude them from timings.

For each pair, compare the bits of every one of the 128,000 finite FP32 logits after prefill, after one fixed additional token and after an appended scripted turn. All 12 timed and 12 boundary pairs matched at all three points. This establishes parity on these histories. Before changing defaults, check real worker and mixed-media traffic, end-to-end latency, cancellation and resume, peak memory and sustained behavior. These measurements do not cover decode throughput or answer accuracy.

Run `python3 -B evals/m5-air/second-pass/tail/score.py` from checkout root for archived checks or `bash evals/m5-air/second-pass/tail/replay.sh` to collect fresh trials with the local checkpoint.

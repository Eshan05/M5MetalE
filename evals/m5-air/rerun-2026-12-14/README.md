# Release replay · December 14, 2026

The current library reproduced the direction of all five headline comparisons on this M5 Air. The absolute numbers varied, including Ollama's timings. Treat these as repeated measurements of specific workloads on one machine. A change since the original session cannot be attributed to a kernel from these runs alone.

| Workload | Published Metal / Ollama | Fresh Metal / Ollama | Fresh comparison |
|---|---:|---:|---|
| Smallest lifetime peak saving, all 12 media pairs | 47.2% | 46.8% | Passed 30% relative target |
| Smallest p95 footprint saving, same pairs | 48.4% | 48.3% | Passed 30% relative target |
| Complete image answer, six pairs | 1,700 / 3,256 ms | 1,396 / 2,758 ms | 1.98× pooled, 1.93× slowest pair |
| Complete spoken-image answer, four pairs | 2,206 / 3,868 ms | 1,706 / 3,242 ms | 1.90× pooled, 1.88× slowest pair |
| Streaming HTTP, eight pairs | 104.4 / 75.6 tok/s | 111.6 / 84.1 tok/s | All eight finished sooner |
| Four active text requests, NVFP4 head, two pairs | 331.3 / 256.4 tok/s | 333.8 / 261.8 tok/s | Aggregate, 512 tokens per burst |
| First playable audio, 24 matched pairs | 106 / 132 ms | 53 / 74 ms | Median, p95 71 / 126 ms |
| Speech synthesis, same pairs | 3.20× / 3.09× real time | 5.71× / 5.14× real time | All 24 completed on each engine |

**Boundaries.** Lifetime peaks reached 2,443 / 4,690 MB. The Earth image exceeded the older 2.41 GB absolute target in both passes. The largest sampled p95 values were 2,377 / 4,690 MB. Process memory excludes the Ollama parent. Relative savings are minima of paired reductions, not ratios of the two maxima.

Both engines answered the three image questions and both encodings of one spoken invoice question correctly on both passes. Both missed the printed code twice. For 7352, Metal returned 4567 and Ollama returned 7569. OCR is included in memory and excluded from the fixed correct-response subset. Complete-response ratios use sums of external wall times. Native first token and Ollama first visible text have different timing boundaries.

HTTP prompt and output counts agreed. All eight texts differed. Four-way BF16 reached 272.7 / 257.1 tok/s with equal lengths and 211.3 / 198.7 with unequal lengths. These are small samples. The four-way target of 415.1 aggregate tok/s remains open. Metal produced first audio earlier in all 24 matched pairs. All 24 seeded Metal WAVs matched the historical files byte for byte. Ollama's sampled audio varied. No listening score is implied.

## Text and sustained performance

The warm CLI delivered 115.52 tok/s with the NVFP4 head and 88.17 with BF16, ten uncached 128-token responses per head. Peak worker footprint was 1,587 and 1,257 MB respectively. All matched their own warm-up. In 24 cached 32K pairs, prepared decode reached 94.29 tok/s against native serial at 88.84. The p95 gaps were 11.33 and 12.41 ms. Both modes matched every archived token sequence.

The opt-in four-row 15-minute replay averaged **92.73 tok/s**, or 92.64 including resets and first tokens. All 652 timed replies matched the saved 128 IDs on the same fiction question, which has a known unsupported attribution. The fastest reply reached 97.10 tok/s, the slowest minute 80.78 and the fastest minute 96.77. The whole-run p95 gap was 12.29 ms. Neither sustained 100 tok/s nor the 4% maximum slowdown target was met.

The last ten minutes averaged 94.17 tok/s. Device-wide GPU energy was approximately 107 mJ/token, compared with 65 mJ/token in the earlier nominal-start run at 81.02 tok/s over that interval. Device counters include other clients. The replay establishes higher observed throughput at a higher energy cost, without controlling for device state.

## Correctness and concurrency

- The fresh-context driver reproduced all seven archived sequences. Only three passed their task checks. Code review, superseded decision, missing evidence and mid-window formatting still failed. The three full 128-token replies ranged from 89.87 to 96.56 tok/s after prefill. These tests exercise direct model answers without the optional source-backed retry.
- The 26-case quality suite passed 16 cases on Metal and 14 on Ollama, with every repeat required to pass. Each engine missed chart and invoice questions and generated descriptions for noise and music. Both preserved the negation in three transcription trials. Median completion was 258 / 302 ms. The small, familiar fixture set cannot establish general accuracy.
- All eight native media batches matched their serial controls by token ID. The original four-request mixed order reached three active requests, the reordered batch four. Reordered bursts averaged 1.270 / 2.346 seconds with 56 / 55 generated tokens. The native sampled-video probes reached one active request. They check frame answers only.
- Two active text requests delivered 197.57 aggregate tok/s and three delivered 265.58. Each width matched the historical token IDs in 20/20 trials. The previous unoptimized control was not timed again.
- Both engines passed 8/8 local OpenCode tasks. Total client time was 11.260 / 12.227 seconds, including startup.

## Audit trail

The [build record](build.json) pins the library, shaders, clients, toolchain and checkpoint. The isolated source copy contained b15102a plus the local reproduction changes, including optional media timestamp instrumentation. No changes to Sources/MetalEngine were required. The Mac was on AC with Low Power Mode off. Measurements used Ollama 0.40.19, Swift 6.3.3 and Python 3.15.2. The quality worker uses Swift 5 language mode. See the [original clients and replay commands](../historical/) and [machine-readable results](summary.json). In paired arrays Metal is first.

The [media chart extract](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/rerun-2026-12-14/media.jsonl) retains only the six fields used to group and plot each observation. The complete raw records are private. The measurement machine keeps them in ~/Dev/Data/MetalEngine/m5-air-202612/rerun-m42l4Om0/evidence. Transfer that directory, history.zip and the pinned tokenizer to rescore elsewhere. The SHA-256 of evidence/manifest.json is d3cdef8d4318120ce3e3b170b16829326035f0487299ba1e66daf1a4161c6c98. The preserved inputs reproduced summary.json byte for byte.

~~~sh
data="$HOME/Dev/Data/MetalEngine/m5-air-202612"
raw="$data/rerun-m42l4Om0/evidence"
shasum -a 256 "$raw/manifest.json"
python3 -B - "$raw/round17/confirm.jsonl" <<'PYTHON' | cmp - <(git show b942557:evals/m5-air/rerun-2026-12-14/media.jsonl)
import json, sys
fields = "name engine block input externalMS peakMB".split()
for row in map(json.loads, open(sys.argv[1])):
    print(json.dumps({k: row[k] for k in fields}))
PYTHON
python3 -B evals/m5-air/historical/score.py "$raw" "$raw" --history "$data/history.zip" |
  cmp - evals/m5-air/rerun-2026-12-14/summary.json
~~~

The restored media, prepared-decode and partial-batch libraries passed file-level SHA-256 checks and each linked with its original Swift client. The original 96-pair speech stress series, older kernel A/B experiments, alternative thermal starts and Instruments captures were not repeated. The historical clients for speech and four-request batches survive, as do their shader bundles. Their complete original Swift library snapshots could not be recovered. These measurements use the current library throughout.

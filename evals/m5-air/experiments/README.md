# M5 Air experiments

Use the checkout's LFM3 Omni model and the existing precision, input sizes and output budgets. Compare against the current implementation, reverse trial order and separate a kernel improvement from a user-visible result. Keep these probes out of the shipping path until quality and workload results justify a change.

1. Direct INT8 KV prefill. Compare full attention including unpack and FP32 carry.
2. Chunked admission. Measure the gap in a running reply when a long prompt arrives.
3. Media feature reuse. Test repeated media, changed inputs and bounded storage.
4. Video pipeline. Overlap frame preparation with vision while preserving timestamps and sound.
5. Batched projections. Compare GPU time at several active row counts.
6. Speculative verification. Check scratch, exact acceptance, throughput and tail latency.

## Reproduce the trials

On the 24 GB M5 Air with the existing Ollama checkpoint, Swift 6 and the [evaluation Python environment](../../requirements-macos.txt), run from the repository root. The local probes read the model store, with no Ollama server required. The first probe needs only Metal 4 and Swift.

```sh
bash evals/m5-air/experiments/replay.sh 1
# Pass 2 through 6 for the other experiments, or all for a sequential run.
```

The script prints the new Scratch directory and leaves all trial data there. Each patch applies to a disposable copy. The archive here contains only the metrics and answer digests. The test machine was connected to AC with Low Power Mode off. These are development fixtures on one machine. Kernel times use GPU command timestamps. Application timers include request processing through the event indicated. All reported medians exclude warmups. No power measurements or new comparisons with external engines are implied.

### 1. Direct INT8 attention

[Probe](Direct.swift) · [162 samples](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/experiments/direct.csv)

The current kernel already uses online softmax. Arm 0 expands a band of up to 4,096 rows once, carries the FP32 state between dispatches and includes both unpack kernels in the timer. Arms 1 and 2 use two and one SIMD groups respectively. They stage a 64 × 128 tile from the same paged INT8 layout directly into threadgroup memory, reusing the 16 KiB tile first for K and then for V. Both preserve the 16-query tile and original accumulation order.

All final FP32 output bytes matched at six shapes, including a partial final page. One warmup and nine order-rotated measurements per shape used synthetic data. Both direct variants lost at every shape. At 512 queries over 32,768 positions the medians were 26.43, 79.00 and 153.82 ms. The direct variants avoid the global FP16 staging buffers but expand the same rows for each query block and head group. Keep the existing kernel.

### 2. Admission while streaming

[Probe](Admission.swift) · [12 trials](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/experiments/admission.csv)

A 64-token session emits one token before another request brings 4,608 tokens. Suppress the usual control IDs and disable early termination to compare exactly 32 and 16 predictions. The control uses ContinuousBatch. The prototype calls the same model methods with two independent INT8 sessions, advancing the first once after each admission chunk and sharing decode thereafter. It computes a prediction even at intermediate chunk boundaries. All trials matched the concatenated reply-ID digest. Four measured rounds reverse order after an excluded warmup.

| Admission | Worst gap in active reply, median | Incoming first ID | Both complete |
|---|---:|---:|---:|
| Current | 1,335 ms | 1,335 ms | 1,609 ms |
| 512 tokens | 167 ms | 1,404 ms | 1,616 ms |
| 256 tokens | 92 ms | 1,563 ms | 1,712 ms |

The 512-token option is the best compromise here. Test variable arrivals, cancellation, queue fairness and state isolation before integrating it into the scheduler. The incoming request pays for the interruption relief.

### 3. Reuse visual features

[Probe](reuse.patch) · [Runner](media.py) · [Results](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/experiments/reuse.csv)

One private test worker caches up to 16 visual feature entries with a combined 16 MiB FP32 payload limit. The probe uses SHA-256 over the source image bytes or the ordered, resized RGB frame pair plus dimensions, with separate type tags. It recomputes sound, timestamps, text and answer state for every request. Cache contents never go to disk. The worker uses the native media defaults. Trial zero warms both paths. Four subsequent paired questions alternate order and wording. Digests cover IDs, input lengths, video metadata and sample times. A file replacement at the same path was checked against a fresh encode.

| Repeated input | First ID without reuse | First ID with reuse |
|---|---:|---:|
| Shapes | 150 ms | 108 ms |
| Code | 348 ms | 256 ms |
| Invoice | 1,089 ms | 604 ms |
| Four-second video with speech | 280 ms | 215 ms |
| Odd frame count with speech | 264 ms | 211 ms |

The feature budget excludes indexing, model state and other process memory. The control bypassed lookup in the same worker, so these are latency results only. The [opt-in runtime cache](../second-pass/features/) adds explicit session isolation, invalidation and reset behavior. A unique image gets no follow-up benefit.

### 4. Overlap video processing

[Probe](overlap.patch) · [Short movies](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/experiments/overlap.csv) · [Longer movie](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/experiments/long.csv) · [Fixture construction](LongMovie.swift)

The hardware decoder publishes each ready pair in presentation order to a single vision consumer. This isolated prototype reopens the clip on its producer task. It retains the frame map, uses an unbounded stream on finite fixtures and does not implement the software fallback. No feature cache is used. The same media runner checked output digests, including the repeated last frame on an odd sample count. Four measured pairs per clip followed warmup. Median first ID fell from 267 to 256 ms and 266 to 252 ms for the short movies. On a 20-second repetition of the four-second clip, preparation fell from 503 to 424 ms and first ID from 986 to 909 ms. A bounded queue, cancellation and more codecs and resolutions remain to be tested.

### 5. Batched decode projections

[Probe](Batch.swift) · [216 GPU samples](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/experiments/batch.csv)

One sweep covers the gate/up and down projections of all 24 checkpoint layers with seeded per-layer activations. All intermediate and final FP32 outputs matched byte for byte. For each of two, three and four active rows, six configurations ran in 12 rotated and reversed rounds after warmup. The control uses 128 threads and two down-projection rows per SIMD group. At width four it was fastest at 5.95 ms. The largest improvement at smaller widths was 0.36%. Keep the current selection. This screen does not measure whole-engine throughput or settle the 400 tok/s goal.

### 6. Memory-efficient speculative verification

[Compact variant](compact.patch) · [Six rounds per case](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/experiments/spec.csv) · [Linked variant](chain.patch) · [Four more rounds](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/experiments/chain.csv) · [Scorer](summarize.py)

The original [same-model verifier](../speculation/) keeps six old convolution rows plus four tentative rows per layer. Both new variants read the old history in place. They stage just the four new rows, then shift history by the number actually consumed and append those accepted inputs. Across ten layers the FP32 staging payload drops from 800 KiB to 320 KiB. This is an allocation calculation. The trial process holds multiple variants, so its peak cannot isolate the change.

The compact probe uses a 32 KiB direct-mapped index of 16-bit positions, verifying actual suffix IDs before proposing up to three tokens. Collisions can discard useful candidates. The linked probe indexes three-token suffixes and keeps a previous-position link per token. It searches for the longest match of up to eight tokens, breaking ties in favor of the most recent. Its index and links together cost at most 96 KiB at 32K, excluding the shared token array. The model still verifies every proposed token. Both variants use the original adaptive threshold and the opt-in four-row layout.

The first series compares serial, original adaptive and compact policies on eight cases. The second compares original adaptive and linked on four cases. Each series uses an excluded warmup for each policy and case, then rotates and reverses order. Throughput is total generated tokens divided by total elapsed seconds, including index setup and excluding the cached prefix. The p95 column in each CSV is the nearest-rank inter-token gap within one reply. The scorer verifies outputs against the reference in each trial and against the original digests for the three 32K cases.

| First series | Serial tok/s | Adaptive tok/s | Compact tok/s | Adaptive / compact accepted per reply |
|---|---:|---:|---:|---:|
| Handoff | 94.34 | 103.24 | 96.65 | 17 / 5 |
| Fiction | 90.72 | 115.63 | 107.90 | 43 / 30 |
| Code review | 89.03 | 86.43 | 89.21 | 3 / 1 |
| Repetitive extraction | 108.37 | 295.60 | 284.20 | 93 / 93 |
| JSON transformation | 109.97 | 138.58 | 135.89 | 40 / 40 |
| Explanation | 107.99 | 107.51 | 108.43 | 0 / 0 |
| Python implementation | 105.00 | 102.71 | 104.34 | 0 / 0 |

Extraction is a copying stress test. The original answer was wrong. Generating the same tokens faster leaves that error intact. Median per-reply p95 gaps on fiction were 11.70 ms serial, 18.45 ms adaptive and 18.63 ms compact. Keep speculation experimental for streaming.

The linked index recovered the original acceptance counts in all four follow-up comparisons. All 176 measured speculative-series replies, including the serial controls, matched their per-case token hashes. On the three long prompts the median index setup time fell from 2.19–5.02 ms to 0.14 ms. That saving did not translate into higher throughput.

| Follow-up | Accepted per reply, both | Adaptive tok/s | Linked tok/s |
|---|---:|---:|---:|
| Handoff | 17 | 103.55 | 103.51 |
| Fiction | 43 | 115.30 | 114.24 |
| Code review | 3 | 83.37 | 82.02 |
| Repetitive extraction | 93 | 243.81 | 235.98 |

The linked structure reduces verifier staging and caps lookup storage. Its overall latency advantage remains unproven. No experiment here changes the shipping defaults.

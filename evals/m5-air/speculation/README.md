# Same-model greedy verification on M5

This experiment checks whether LFM3 Omni can produce several consecutive text tokens per weight read. It runs in a disposable copy of the library. The CLI, server and scheduler keep their existing defaults.

## Findings

Keep ordinary decoding as the default. Across 36 pairs on three cached 32K prompts, adaptive lookup raised pooled throughput from 79.27 to 81.71 predictions/s (+3.1%). Device GPU energy was effectively flat at 61.55 and 61.45 mJ per prediction. Every prompt had a longer p95 gap. These 114.5 seconds of timed decoding were interleaved with resets and separate prefills.

| 32K prompt | Serial → adaptive tok/s | Pairs faster | p95 gap, ms | GPU mJ/token |
|---|---:|---:|---:|---:|
| Code review | 79.99 → 75.98 | 3/12 | 14.12 → 18.20 | 61.84 → 64.82 |
| Incident handoff | 78.75 → 81.13 | 8/12 | 15.02 → 26.44 | 61.13 → 60.69 |
| Fiction analysis | 79.09 → 89.09 | 11/12 | 14.55 → 27.57 | 61.68 → 58.85 |

On a separate four-way 32K run, serial, adaptive, fixed lookup and Jacobi produced 86.91, 94.03, 86.45 and 63.03 predictions/s respectively. The adaptive verifier accepted 43 guesses in 21 calls on fiction and only 3 in 6 calls on code review per 128-token reply. With the same number of emitted IDs, an adaptive trial saves time only when verification and bookkeeping together cost less than the serial work they replace. A verification call can cost more than two serial predictions. On the separate 4K sweep, serial reached 100.63 and adaptive reached 104.22 predictions/s.

Fresh prompts show why throughput alone can mislead. Adaptive lookup reached 221.94 predictions/s copying rows, but both modes started with the first row instead of the requested last eight. The JSON transformation reached 125.52 versus 103.13 predictions/s and hit the 128-ID cap before completing the array. The explanation and Python function accepted zero guesses. The early-stop case terminated in two predictions. These are performance and parity checks. No task-quality gain is claimed.

All 13,128 measured speculative predictions matched the serial or archived IDs, including repeats. Separate fresh processes on the same 32K fiction prompt peaked at 1760.8 MB for serial and 1759.6 MB for adaptive lookup. These peaks include model loading, prefill and replay state. One pair of processes cannot resolve small allocation differences.

## Mechanism

The [probe](verify.patch) shares NVFP4 projections over a block containing the current input and up to three guessed successors. Every row uses its own absolute position and causal bound. Nearby queries for a full-attention tile run in adjacent threadgroups. The verifier preserves the original tile sizes and reduction order, using row-specific attention across split boundaries. The sliding window keeps 256 visible positions in a 1,024-position ring. The four candidate rows cannot overwrite visible past entries.

[Verify.swift](Verify.swift) accepts the longest matching prefix of guesses and emits the target's next prediction, stopping on EOS or the limit. It advances the session only by the number of inputs actually consumed. Rejected KV rows are overwritten before reuse. Each convolution records its six incoming rows and up to four gated inputs so the verifier can commit the exact history at any acceptance length. This scratch space uses 819,200 bytes across ten convolution layers. All drafted tokens pass through the same target. There is no second model, additional training or cross-request text index.

| Mode | Proposal rule |
|---|---|
| serial | Ordinary prepared greedy decoding |
| suffix | Find the longest preceding match of the current last 2–8 IDs. Propose up to three following IDs from the most recent occurrence. |
| adaptive | Start at a minimum match of three. Raise it by one after each zero-acceptance block, capped at six. Reset on acceptance. With no match, continue serially. |
| jacobi | Start with suffix lookup. Fill remaining positions with stale predictions from beyond the previous mismatch, then the previous input ID. Verify the block and discard incorrect guesses. |

The lookup is a per-request latest-occurrence hash index. A hash collision can waste a proposal. The target still checks the guessed IDs. The Jacobi experiment tests a single rolling block. The full parallel branches and candidate pool of [Lookahead Decoding](https://arxiv.org/abs/2402.02057) remain untested. The lookup policies are simpler than the suffix trees in [SuffixDecoding](https://arxiv.org/abs/2411.04975).

## Measurement

Apple M5 Air, 24 GB. Both arms use the local LFM3 Omni checkpoint, four-row projections, NVFP4 output head, INT8 full attention, FP32 sliding cache, and identical greedy suppression and stop IDs. One excluded warmup per policy and case. Timed runs rotate order every two rounds and reverse it every other round. The same cached prefix is restored before each reply. The timed interval includes the last input token, construction of the lookup index, verification, any fallback and output callbacks. Initial prefill, cache reset and IPC are outside it. Generated stop IDs count as predictions.

- Throughput divides total emitted predictions by total timed seconds. p95 uses the pooled within-reply prediction gaps, including short gaps between tokens delivered together. A faster overall answer can still have longer pauses.
- GPU energy uses the device-wide IOReport GPUmJ channel over each reply handshake. Other GPU clients and sampling overhead affect it. Peak MB is the cumulative process physical footprint in decimal MB. Only the memory cases run each policy in a separate process.
- Long and short cases check archived token sequences. Fresh and boundary cases check identical IDs against serial decoding. A match demonstrates parity on those inputs. It does not establish factual accuracy or equivalence for arbitrary prompts, sampling or another checkpoint.
- The longer comparison repeats three cached 32K prompts for twelve pairs each. This exercises back-to-back requests with alternating policies and a separate prefill between cases. It cannot establish continuous service throughput over 15 minutes.

## Replay

Use an M5 Mac with Metal 4, Swift 6, the [archived checkpoint](../../long-context/manifest.json) and the existing reference Python environment with tokenizers. IOReport access is required for device energy. From the checkout root run

~~~sh
out=$(mktemp -d "$HOME/Dump/Scratch/speculative.XXXXXXXX")
.venv-ref/bin/python -B evals/m5-air/speculation/benchmark.py "$out/run"
python3 -B evals/m5-air/speculation/score.py "$out/run/"*.jsonl > "$out/results.csv"
~~~

Pass one of the following to the benchmark command to isolate a suite. Each invocation takes a new output directory.

| Switch | Workload |
|---|---|
| --suite long | Four modes, four measured rounds, 32,640 inputs and 128 predictions |
| --suite short | Serial and adaptive, four measured rounds at 4,096 inputs |
| --suite fresh | Extraction, JSON transformation, explanation, implementation and early stop |
| --suite boundary | Forced verification across 256, 1,024, 4,096 and 8,192 positions |
| --suite soak | Twelve serial/adaptive pairs per long input |
| --suite memory | Separate processes on the same 32,640-token fiction input |

[Scoring](score.py) rejects incomplete trials, token divergence and mismatches against the 4K IDs or 32K digests. The [original trials](trials/) retain per-reply IDs, callback times, verification counts and energy samples, including warmups. [Saved aggregates](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/speculation/results.csv) include answer digests and unrounded token counts.

Rebuild and compare the published rows from this directory with Bash and Python. No model or GPU is required.

```bash
python3 -B score.py trials/{long,short,fresh,boundary,soak,memory-serial,memory-adaptive}.jsonl.gz | cmp - results.csv
```

# LFM3 Omni measurements on the M5 Air

[December 14 release check](rerun-2026-12-14/) · [Recovered drivers, kernels and fresh replay](historical/)

[Rebuild the published report or collect new measurements](repro/) with the pinned environment, benchmark inputs and archive checksums.

[M5 Air optimization roadmap](second-pass/) lists the ordered experiments and links to [historical results](second-pass/#historical-results-on-the-24-gb-m5-air).

[Automated TensorOps tile search](tile-search/) records the double-buffering experiments and full-model prompt timings. The runtime retains the original schedule.

[Six M5 experiments](experiments/) cover compressed prefill, streaming interruptions, visual feature reuse, video overlap, batched projections and speculative verification.

[Four-row experiments](energy/fused.md) compare the post-fusion layouts and GPU handoff.

[Feed-forward normalization and weight layout comparisons](ffn/) cover matched 4K and 32K prepared generation and isolated GPU timings.

[December 13 optimization measurements](sweep/) cover image preparation, normalization, attention and batching.

[Grouped-attention results](attention/) cover the INT8 decode dispatch, [32K prefill and answer checks](attention/#long-context-prefill) and the separate cache precision experiment.

### 32K conversation reuse

[Paired worker runs](prefix-cow.csv) · [Logit checks](prefix-logits.txt) · [Replay instructions](../../agent/README.md#prefix-replay)

Two runs reversed the order of the same NVFP4 worker with 0 and 64 MiB of inactive storage. After a short interruption the worker reused 32,621 of 32,644 tokens. Two separate requests with identical system instructions reused 32,256 of 32,628 tokens. Generated events and finish reasons matched in every pair.

| 32K replay | Inactive cache off | 64 MiB copy-on-write cache |
|---|---:|---:|
| Resume after short interruption, first event | 14.87–16.86 s | 91–112 ms |
| Branch from shared instructions, first event | 15.67–16.73 s | 288–304 ms |
| Worker peak across both, decimal MB | 1,806–1,807 | 1,809 |

The paired increases were 3 MB and 2 MB (0.17% and 0.11%). These are lifetime physical footprint peaks rounded to the nearest MB, measured with macOS `ledger_phys_footprint_peak`. The differences describe these replays only. They do not measure the allocated size of each cache entry or a change in decode speed.

After the paired run, a slot accounting fix reserved one of the 16 slots for a restored shared checkpoint. The paired workload never filled the slots. The final build matched all 128,000 next-token logits bit for bit at 16 restoration points with identical prefill chunking.

**Two unrelated 32K chats.** In a [separate eviction check](prefix-overlap.csv), a second 32,621-token prompt replaced the short interruption. The default 64 MiB budget dropped the first chat and replayed it on return (19.35 s, 1,809 MB peak). With inactive caching disabled the return took 18.10 s at 1,807 MB. The optional 256 MiB budget reused 32,621 tokens and returned in 147 ms at 1,964 MB peak (8.7% above disabled). All three produced identical events. Each mode ran once in that order with a shared uncached reference. These timings illustrate eviction behavior, not a controlled estimate of cold prefill speed.

### Earlier full snapshots

[Prefix cache measurements](prefix-cache.csv) and [replay instructions](../../agent/README.md#prefix-replay) cover returning to an earlier conversation and branching under identical system instructions. The NVFP4 comparison used the previous single-conversation worker (`Sources/Runtime/AgentWorker.swift` from `a4b3ed5`) with the same prefill kernels. The BF16 reference used the new worker with a zero inactive budget. The `mib` column records the inactive budget, with zero for the original worker.

| NVFP4 input | Tokens reused | Previous first token | With reuse | Paired runs |
|---|---:|---:|---:|---:|
| Resumed conversation, 1,199 tokens | 1,176 | 361.5 ms | 37.3 ms | 4 |
| Shared system block, 1,183 tokens | 1,024 | 351.4 ms | 56.2 ms | 4 |
| Resumed conversation, 32,644 tokens | 32,621 | 14,808 ms | 104 ms | 1 |
| Shared system block, 32,628 tokens | 32,256 | 15,319 ms | 280 ms | 1 |

Values are medians for the short prompts. The near-limit pair used `--rows 4200 --rounds 1`. It illustrates a cache hit on repeated input. First-time prefill and sustained decode are separate measurements. All paired output digests matched. The near-limit process peak across both requests rose from 1,829 to 2,237 MB. The 256 MiB cap applies to saved state and token IDs only. With two short BF16 pairs, resumed requests took a median 39.9 ms with reuse versus 367.0 ms without it.

[Paired-row GPU energy measurements](energy/) include the 32K screen, confirmation and longer check, with a standalone scorer.

[GPU stage timings and replay instructions](profile/) cover the 4K and 32K prepared decoder.

MacBook Air, Apple M5 with 10 GPU cores and 24 GB unified memory, macOS 26.6, Swift 6.3.3, release builds. The [manifest](../long-context/manifest.json) identifies the local model and tokenizer by digest. The comparison runtime was Ollama 0.40.19. Local tests use the installed checkpoint, no draft model and greedy text generation. Speech synthesis samples its own audio tokens. Measurements come from one laptop. These are development and regression examples.

## Recheck the data

From the checkout root, the report and chart check need only Python 3. The last two commands also need the recorded local checkpoint. Rescoring existing answers does not run inference.

```sh
python3 -B evals/m5-air/report.py
python3 -B evals/m5-air/charts.py --check
python3 -B evals/long-context/run.py score evals/m5-air/prepared.jsonl evals/long-context/results/ollama.jsonl
python3 -B evals/opencode/verify.py -v
```

Run [charts.py](charts.py) without `--check` to regenerate the project README charts. The energy chart uses the [component measurements](#energy-per-token-and-per-answer). The batch and speech charts use the [release summary](rerun-2026-12-14/summary.json). The media chart uses the [paired input records](rerun-2026-12-14/media.jsonl). The four-row chart also uses the nominal and warm start endurance records. The [historical report rebuild](repro/) covers the earlier endurance charts.

The last command runs live worker and CLI tests. The scorer checks four short answers and required facts in three longer replies. It cannot certify all claims in a response. The fiction reply, for example, passes the required facts but introduces an unsupported literary attribution.

## Energy per token and per answer

The [energy chart](energy.svg) uses the [text](energy/text.csv) and [media](energy/media.csv) measurements. Each engine ran alone on AC power with Low Power Mode off. Each block started a fresh worker per engine, excluded a separate warmup and used the same prompt order across engines. Engine order varied across blocks.

- **M** is MetalEngine with its default NVFP4 output head for text and BF16 head for media. **V** is MLX-VLM 0.8.4 on MLX 0.32.5. **O** is Ollama 0.40.19. **H** is a separate MetalEngine BF16 text control, excluded from the chart. All used the same LFM3 Omni checkpoint.
- **Text** covers eight blocks of three [prompts](../../docs/PERFORMANCE.md#prompts) with 29, 34 and 2,049 input tokens. Divide each component's summed millijoules by 3,072 generated tokens per engine. Each reply reached 128 tokens. MetalEngine used less combined energy in all eight blocks against both engines. MLX-VLM used less GPU energy alone.
- **Media** covers six blocks of two image tasks and two encodings of the same spoken invoice question. Divide summed millijoules by 1,000 and by 12 replies per engine per category. All 72 responses passed the answer checks. MetalEngine used less combined energy than Ollama in six of six blocks and less than MLX-VLM in four of six. The small media differences against MLX-VLM were within run-to-run variation.

The [macOS IOReport counters](repro/counters.py) estimate device-wide energy during the full request, including prompt processing. The chart sums GPU, DRAM and CPU once each. The duplicate GPU counter is a cross-check. Other processes can contribute. These measurements exclude model loading and do not measure battery drain or wall power.

## New release measurements

On December 12, 2026, the Mac was on AC power with Low Power Mode off. The CLI speed test, seven-case replay, sustained test and loopback comparison run separately. An earlier time series is a historical reference. Background load and thermal conditions can differ between runs.

### Short text

[CLI blocks](cli.jsonl) use four fresh workers in NVFP4, BF16, BF16, NVFP4 order. Each excluded one warm-up and then processed five independent turns. The default prompt has 25 tokens including the template. All 20 replies reached the 128-token cap without prefix reuse. Within each process, decoded text was identical to its warm-up. The two output heads can give different answers.

```sh
swift build -c release --product lfm3-check
for head in nvfp4 bf16 bf16 nvfp4
do
    ./metal bench --head "$head" --runs 5 --max-tokens 128
done
```

The client times the first token line and subsequent intervals after loading the worker. The rate for one reply is `(streamed − 1) / (last − first)`. The table pools equal-length replies using the harmonic mean of the recorded rates. CLI measurements include the worker pipe and Python processing, exclude terminal drawing, and report decimal MB for the worker's lifetime physical footprint. A benchmark JSON includes the input prompt. Inspect it before sharing custom runs.

### Long context

[Current prepared replay](prepared.jsonl) uses all seven archived cases once. Three have 32,640 prompt tokens followed by 128 outputs. One case has a 16K budget. Compare first-turn prefix time, follow-up time to first token, decode gaps and answer quality separately. The [Ollama archive](../long-context/results/ollama.jsonl) uses the same cases but was collected earlier. See the [replay instructions](../long-context/README.md) for the two transports.

```sh
out="$HOME/Dump/Scratch/metal-eval-$(date +%s)"
mkdir "$out"
LFM3_PREPARED_DECODE=1 python3 -B evals/long-context/run.py native --cache q8 --repeats 1 --output "$out/replay.jsonl"
zsh evals/m5-air/endurance.zsh "$out/endurance"
python3 -B evals/m5-air/score_endurance.py "$out/endurance/soak.jsonl"

# A separate 15-minute run using the experimental M5 layout
zsh evals/m5-air/endurance.zsh "$out/four" --four-rows
python3 -B evals/m5-air/score_endurance.py "$out/four/soak.jsonl"
```

The endurance command builds into a new directory, writes the fixture and keeps raw per-token results. Allow 15 minutes plus compilation, loading and prefill. It restores the convolution history and sliding buffers, then resets the cursor on append-only KV after each reply. Each attempt processes the last prompt ID after a fixed 32,639-token prefix. The worker predicts 128 IDs and consumes 127 of them. The cursor therefore ends at 32,767. The reported input plus output length is 32,768.

The December 13 fused run tested the default row layout, NVFP4 head, INT8 full-attention cache and FP32 sliding cache after the normalization change. On AC power with Low Power Mode off, all 501 measured replies matched the saved output digest. The fixed fiction response still has the attribution error noted above. During minute three the machine was also running CPU-intensive browser and Node work. All intervals are included. The earlier prepared run and this one averaged 7.09 W and 5.31 W of estimated device GPU power respectively. A difference in sustained rate across these runs cannot establish the effect of fusion. See the [matched short comparisons](ffn/) for that question.

Over the final ten minutes the pooled rate was 67.82 tok/s. The 128-token wall clock including resets averaged 14.75 ms per token, with 14.40 ms inside GPU commands. At unchanged GPU time, eliminating all other time would yield at most 69.5 tok/s. With unchanged time outside the GPU, 100 tok/s would require about 9.65 GPU ms per token, a 33% reduction. At unchanged device GPU power (4.49 W over those ten minutes), that would also require about 45 mJ per token versus 66 mJ observed. These are conditional budgets.

Only the initial warm-up is excluded. Pool all 127 intervals per reply. The wall rate includes state restore, first token and measurement overhead. Percentiles use nearest rank. Minute groups use request start time. The reference hash is SHA-256 of the compact JSON array of generated integer IDs. A failure to match must be reported independently of speed.

[Paired unpacking, nominal start](unpack-nominal-endurance.json) · [Paired unpacking, warm start](unpack-endurance.json) · [Four-row retry](four-retry-endurance.json) · [First four-row run](four-endurance.json) · [Fused run](fused-endurance.json) · [Prepared run](prepared-endurance.json) · [Earlier serial run](metal-endurance.json) · [Earlier Ollama run](ollama-endurance.json)

The native runs use a cached prefix. The Ollama runner managed its own prefix hits and local transport. These are separate 900-second trials, not randomized head-to-head samples. Multiple replies to a fixed question measure stability and speed only. Optional `--counters` consumes a separately collected series of device energy and performance-state deltas, approximately one sample per second. The scoring script uses file growth to locate the end of the warm-up and excludes partial intervals. Energy estimates include all GPU clients. On-device model energy, total system energy and thermal causality cannot be inferred from them.

### Same client over HTTP

```sh
python3 -B evals/m5-air/compare_http.py "$out/http"
```

The [archived HTTP measurements](http.jsonl) retain all 20 rows including warm-ups. Each answer is represented by its SHA-256 digest over UTF-8 text. Divide all 1,024 measured output tokens on each arm by the sum of its eight wall times to include the full delivery cost.

The [driver](compare_http.py) starts only temporary loopback servers and writes to a new directory. One HTTP client sends identical requests to `/v1/chat/completions` with a 128-token cap, greedy decoding and streamed usage. The timer starts before opening the connection, measures first visible text and ends at the final SSE marker. There are four fresh processes in Metal, Ollama, Ollama, Metal order. Each gets an unscored warm-up and four prompts. Reverse prompt order in the second half. This compares the delivered products with their own templates and caching policies. Check prompt and output counts before treating latency as evidence of faster decoding. This test does not grade the answers.

## Earlier experiment extracts

These records keep sample-level data or minute summaries from earlier development snapshots. Raw waveforms, large fixtures, private machine paths and temporary builds are omitted. The extracts support recalculation of reported metrics. Rebuilding today's executable does not reconstruct every prior development binary.

| Record | Workload and interpretation |
|---|---|
| [Decode](decode.jsonl) | Round 23, 3 × 8 alternating pairs after one warm-up per arm and case. `both` combines CPU command preparation and fused cache updates. Same NVFP4 head and INT8 cache in both arms. 128 predicted IDs per cached replay, including the first prediction in the timer. `time` and `gpu` use seconds. Gaps rounded to microseconds. |
| [Media](media.jsonl) | Round 17, 6 inputs × 2 orders × 2 engines. `share` uses the shared-tile kernel, original BF16 head and FP32 KV, 4,096 context. Each process warms before measurement. Input token counts match. First-ID and first-visible clocks differ. `externalMS` covers full delivery. Ratios divide summed Ollama times by summed native times. |
| [Quality](quality.jsonl) | Separate development suite, 26 inputs across both engines. An input passes only if every attempt passes. The 6 ChartQA items are a small sample from the [human-authored split](https://github.com/vis-nlp/ChartQA). Exact-answer grades are archived. A 5% numeric tolerance gives both 4/6. |
| [Batches](batch.jsonl) | Round 10, two orders. `joined` is the native batch executor, `base` the prior executor. Pool output count over burst wall time. Same output counts within each comparison. Native times include tokenization through final IDs. Ollama includes local HTTP and text delivery. |
| [Mixed concurrency](concurrent.jsonl) | Round 10, two orders per scenario. Only `reordered` had four active native streams together. Native emitted 56 tokens and Ollama 55. The original order peaked at three active native streams. Sampled video has no comparable Ollama row. |
| [Speech](speech.jsonl) | Round 5. Blocks 0–7 used different voice and frame budget defaults. Four blocks included CPU load. Blocks 8–9 matched voice prompt and budget. Each block has 12 pairs after warm-up. First delivery means 1,440 24 kHz mono PCM samples available at the client. Times are seconds. Keep the incomplete request in the completion count and exclude that pair from latency and rate summaries. |
| [OpenCode](agent.jsonl) | Round 12, OpenCode 2.5.1, baseline BF16 provider. Two orders for lookup, follow a reference, missing evidence and an edit. Elapsed seconds include client startup and exit after model warm-up. |

The media table includes the shapes, highlighted field and globe in the image speed ratio, plus two encodings of a spoken invoice question in the mixed ratio. Both engines failed `ocr768` in both orders. The expected value was 7352. The native model returned 4567, Ollama returned 7569. Memory includes that failed case. Each process peak includes its warm-up. Per-request p95 footprint uses samples roughly every 10 ms. Neither measure includes the Ollama parent. Mapping and process accounting can differ. The batch polling interval was about 15 ms.

## Answer quality on the separate development set

| Check | MetalEngine | Ollama |
|---|---:|---:|
| Invoices and generated charts | 3/9 | 4/9 |
| Public ChartQA, exact | 4/6 | 3/6 |
| Spoken question and image | 1/2 | 1/2 |
| Text revision, missing evidence and formatting | 3/3 | 3/3 |
| Speech with pauses, negation or reduced volume | 3/3 | 3/3 |
| Abstention on silence, music and noise | 1/3 | 0/3 |

The native silence guard skips model execution on exact digital silence. It accounts for the abstention difference. Both produced words for the musical tone and noise. No side won across all categories. The [long-context archive](prepared.jsonl) is a separate test. Its raw document questions bypass source verification.

## What limits decode?

The [same-model verification experiment](speculation/) tests how many predictions can share a weight read, with greedy output checks, token gaps and energy measurements.

| Logical read in a 32K step | Bytes |
|---|---:|
| Packed projections and scales | 824,776,704 |
| Quantized vocabulary projection | 147,456,000 |
| INT8 full-attention KV, including scales | 213,909,504 |
| FP32 sliding attention window | 5,242,880 |
| Total | 1,191,385,088 |

Matrix counts sum the packed and scale buffer lengths per projection. The full cache uses 136 bytes per 128-element cached vector, including four half scales. The sliding window uses four bytes per element. These are logical payloads for a full window. Actual traffic also depends on locality, other activations, re-reads and system activity. For example, 93.18 tokens/s implies 111 GB/s of logical reads under this assumption. Dividing by [Apple's specified memory bandwidth](https://www.apple.com/macbook-air/specs/) would not measure utilization.

In the controlled native trial, divide summed GPU command durations by summed elapsed time for each mode. At unchanged GPU time, removing every remaining gap from the prepared path would bound throughput at `93.18 / 0.9725 ≈ 95.8` tokens/s. This conditional estimate applies to that trial alone. It cannot prove maximum efficiency, and GPU time alone cannot distinguish bandwidth from compute or synchronization costs.


# Share INT8 keys and values across query heads on the M5 Air

This December 13, 2026 experiment changes a dispatch decision in [LFM3GPU.swift](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift). For 257 through 8,191 visible positions on Apple GPU family 10 with 16 query heads and four INT8 KV heads, each group now evaluates four queries. This uses the existing [grouped shader](../../../Sources/MetalEngine/Shaders/lfm3_gqa.metal). The 8,192+ path already shared all four. The 256-and-under path keeps the original dispatch because too few groups are available to keep the GPU busy in several short cases. The change preserves the tile sizes, accumulation order, cache representation and allocation. Only split attention changes. The long multi-token TensorOps prefill path is separate.

## Prepared replies

| Input length | tok/s before → after | GPU mJ/token before → after | p95 token gap before → after |
|---:|---:|---:|---:|
| 4,096 | 108.73 → 110.53 | 101.65 → 96.06 | 9.55 → 9.46 ms |
| 7,936 | 101.38 → 105.33 | 99.20 → 91.29 | 10.71 → 10.24 ms |

The throughput gains were 1.66% (descriptive 95% interval 1.22–1.95%) and 3.89% (3.29–4.50%). Estimated GPU energy per token fell 5.50% (5.34–5.70%) and 7.97% (6.90–9.05%). All six prompt/length combinations improved in pooled throughput. Code review at 4,096 had a small p95 regression from 9.59 to 9.77 ms and its throughput interval included a tie. The first length finished at nominal thermal state. At 7,936, 46 of 48 trials finished at fair. Do not treat the two lengths as a controlled thermal comparison.

The M5 Air was on AC with Low Power Mode off. Both arms used the default NVFP4 head, INT8 full KV and FP32 sliding KV without paired rows. The release experiment build switched between original (0) and grouped (1) in-process. For each length we took token suffixes from [three known prompts](../../long-context/manifest.json), prefetched all but the last ID and restored the mutable state and position before every reply. Each layout had one excluded warmup and eight measured 128-ID greedy replies per prompt. Consecutive pairs reversed order in two-round blocks. The 4,096 case crosses the change from 64 to 256 positions per tile after the first prediction. The longer case stays below 8,192 throughout. These suffixes measure performance and ID stability, not comprehension of truncated source text.

Throughput is predictions divided by summed Swift generation times, including first prediction but excluding cache restoration and initial prefill. The nearest-rank p95 pools the 127 within-reply gaps. We resample 5,000 times in two-round blocks within each prompt using the [energy scorer](../energy/score_energy.py). Time-adjacent blocks share load and thermal history. All measured trials count. The [4,096](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/mid.jsonl) and [7,936](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/upper.jsonl) replies matched the [saved IDs](ids.json) exactly. The shorter input also matched the earlier [profile](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/profile/rows.jsonl). Fresh release sessions reproduced all 128 IDs for every combination of the three prompts and three lengths (4,096, 7,936 and 32,640). The 32,640 comparisons used the earlier profile digests. These nine checks cover 1,152 predictions. The standalone grouped-kernel check matched every partial and statistic at 25 lengths.

Device-wide GPU mJ come from the IOReport GPU energy counter around each reply, with a maximum difference of 0.11 ms between the bracket timer and Swift. Other apps can contribute. Device DRAM energy per token was 39.80 → 39.71 and 40.98 → 40.62 mJ. Four queries sharing a single vector load remove three of four logical requests for that vector. Memory caches can service duplicate requests. There is no claim of 75% lower physical bandwidth or reduced peak memory.

## Kernel screen

[Raw dispatch times](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/micro.csv) cover 32 input lengths with seeded input and real INT8 pack kernels, 128 threads per group and the same tile sizes as the runtime. A warmup compared every byte of partial results and softmax statistics for the alternatives at each length. Twelve timed rounds rotated and reversed layout order. Times are GPU microseconds per first-stage dispatch averaged within the command buffer. They exclude the final reduction. The same allocation is reused, so cache behavior can differ from real generation.

- Below 8,192, g1/g2/g4 mean one, two or four queries sharing loads. At 4,096 the median fell from 65.94 to 35.22 μs. At 8,191 it fell from 127.46 to 71.92 μs. At 128, grouping four took 8.61 μs versus 6.27 μs for one.
- For longer inputs, g4 was the control. u2/u4 request loop unrolling, s broadcasts scales with SIMD shuffles and page specializes addressing for four KV heads. At 32,768, the control took 279.36 μs. The fastest alternative took 279.00 μs. The scale broadcast took 355.57 μs. None justified changing that path.

At 32,768 positions full attention logically consumes 6 layers × 4 KV heads × 2 vectors × 136 bytes × 32,768 positions = 204 MiB per prediction. That includes four half scales per 128-element vector. This is payload accounting, not a DRAM measurement.

## Recheck

From the checkout root run `python3 -B evals/m5-air/attention/score.py`. This checks the paired runs, token digests, dispatch series and recomputes the estimates with the standard library. It does not execute the model. The trials are development measurements on one Mac. No Ollama run was included.

Run the [grouped kernel check](CheckGrouped.swift) from the checkout root on an M5. It compares the single and grouped kernels using deterministic inputs and the production page packer. It needs no model weights.

```sh
swift build -c release --product lfm3-check
out=$(mktemp -d "$HOME/Dump/Scratch/attention-check.XXXXXXXX")
swiftc -O -swift-version 6 -I .build/release/Modules evals/m5-air/attention/CheckGrouped.swift \
    .build/release/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/check"
"$out/check"
```

## Separate 4-bit experiment

In an isolated bundle we changed both K and V on full-attention layers to signed 4-bit codes from −7 to +7, stored with a bias of eight. Each block of 32 elements kept a half scale based on the maximum absolute element divided by seven. Both cached decode and prefill read the new layout. The model weights and output head remained NVFP4, sliding attention remained FP32. A CPU check compared scales, packed codes and unpacked half values at ten rows spanning page edges and the last row of both formats.

Payload per vector including scales fell from 136 to 72 bytes, or 204 to 108 MiB across a full 32,768-position cache. The test kept the INT8-sized buffer allocations. This says nothing about process memory saved. Under the same synthetic inputs and 512-position tiles, [20 alternating pairs](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/bits.csv) of 24 grouped dispatches each gave medians of 283.39 μs for INT8 and 281.20 μs for INT4. INT4 won 12 of 20 pairs. The much smaller payload did not produce a comparable reduction in kernel time.

The separate quality screen uses [the archived prompt splits](../../long-context/manifest.json), including the full follow-up turn. Both formats ran through the same compiled benchmark and original dispatch policy with distinct shader bundles. One greedy answer per format, per case. Scores use the existing expected strings or exact answer as defined in the fixture. Timing fields here are diagnostic only. The run order varied, some development work overlapped and some replies are very short. The 4-bit shader stays outside the release build.

[Recorded answers](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/precision.jsonl) score **3/7 for both formats**. Both passed incident handoff, fiction analysis and the document join. Both failed code review, the superseded decision, missing evidence and structured output. On missing evidence, both returned `AMBER-8773` instead of `UNKNOWN`. The raw model ran without the opt-in document verification policy. Four of seven output sequences differed between precisions. The scores are too limited to establish quality equivalence.

```sh
python3 -B evals/long-context/run.py score evals/m5-air/attention/precision.jsonl
```

## Multimodal prefill parity

[CheckPrefill.swift](CheckPrefill.swift) compares the current GPU kernels against the versions immediately before the prefill changes. Run it on an M5 with Metal 4 support. It needs no checkpoint. The reference patches are applied only in a temporary directory.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/check-prefill.XXXXXXXX")
cp -R Sources/MetalEngine "$out/reference"
patches="$PWD/evals/m5-air/historical"
(cd "$out/reference" && git apply --unidiff-zero "$patches/prefill-swiglu.patch" &&
  git apply --unidiff-zero "$patches/banded-prefill.patch" &&
  git apply --unidiff-zero "$patches/long-prefill.patch" &&
  git apply --unidiff-zero "$patches/prefill-schedule.patch" &&
  git apply --unidiff-zero "$patches/prefill.patch")
swiftc -O evals/m5-air/attention/CheckPrefill.swift -o "$out/check"
"$out/check" "$out/reference" Sources/MetalEngine
```

- **Vision attention** visits neighboring query tiles for the same head and masks only a partial key tile. The test covers 1 through 8,160 patches with nonzero padding to detect leakage.
- **Causal convolution** divides each channel into strips. Only the first strip uses the old history, and it is the only writer of new history. The check carries that state across thirteen successive chunks at two kernel lengths and compares both outputs and history after each dispatch.
- **NVFP4 projections** use 16 output columns for 32 or 64 padded rows on M5. Larger shapes share unpacked weight blocks across SIMD groups. At 352, 416 and 480 rows the last threadgroup has one idle SIMD group. It still unpacks weights and reaches both barriers, skipping only the matrix operation and store. This keeps the same 32-row padding. Full 512-row chunks and larger multiples of 256 retain four groups of 64 rows. The check compares every FP32 output against a single-group reference at both FFN widths and the narrower key/value width, for every 32-row bucket through 512 and three larger media cases.

The check requires identical output bytes for these synthetic inputs. End-to-end checks still need the real checkpoint, processor and prompts.

### Replay the M5 text schedule

[Paired measurements](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/prefill.csv) use LFM3 Omni, the NVFP4 output head and two warm release workers with no reused prompt prefix. Each case has two excluded warmups. The [driver](prefill.py) rotates cases, alternates which worker runs first (0 is the previous schedule), and checks emitted bytes, control IDs and termination before recording times. First output starts at the request write and ends on the first bytes or control event. Wall time includes the worker's final response.

The 16 prompt lengths exercise all 32-row buckets in a 512-token chunk. The four-token limit deliberately truncates these replies. Median first output at 342 tokens went from 162.9 to 127.4 ms over six pairs. At 502 tokens the full-chunk path stayed within 0.1%. In a separate series of 15 log prompts, median first output at 321 tokens went from 162.1 to 127.4 ms over four pairs. Both builds reported the correct last reading on 12 of 15 logs. They missed the same three at 376, 486 and 684 input tokens. These are prefill results. The single-token decode kernels are unchanged.

Run from the checkout root with the local `lfm3-omni:latest` checkpoint. The schedule patch changes projection scheduling alone. The patches in the parity check above recover the older reference for byte comparisons.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/prefill-pairs.XXXXXXXX")
patches="$PWD/evals/m5-air/historical"
for arm in ref after; do
  mkdir "$out/$arm"
  cp -R Package.swift Sources "$out/$arm/"
  (cd "$out/$arm/Sources/MetalEngine" && git apply --unidiff-zero "$patches/prefill-swiglu.patch")
done
(cd "$out/ref/Sources/MetalEngine" && git apply --unidiff-zero "$patches/prefill-schedule.patch")
for arm in ref after; do
  swift build --package-path "$out/$arm" -c release -j 3 -Xswiftc -enable-testing --product lfm3-check
done
python3 -B evals/m5-air/attention/prefill.py "$out/ref/.build/release/lfm3-check" \
  "$out/after/.build/release/lfm3-check" > "$out/pairs.csv"
```

## Long-context prefill

### Banded prefill on M5

[Paired timings and output hashes](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/banded-prefill.csv) · [Parity checks](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/banded-parity.txt) · [Replay instructions](#replay-the-full-comparison)

For INT8 full attention above 4,096 positions, the worker expands at most 4,096 keys and values per head at a time. Each pass continues the same FP32 running maximum, normalization sum and unnormalized output. The final pass applies the gate. All history remains visible. The 64-key tile order, probability precision, stored KV representation and sliding window stay intact.

At 32,768 positions with four KV heads, the two FP16 staging buffers shrink from 64 to 8 MiB. A 512-token chunk uses 64 KiB of additional state and reuses the output buffer for the running numerator. These are allocation sizes. The measured process peak also includes model weights, the working cache and the allocator.

| Six fresh sessions per arm, median | Previous grouped path | Banded path |
|---|---:|---:|
| Prompt processing | 16.697 s | 15.968 s |
| Time to first ID | 16.708 s | 15.979 s |
| Peak physical footprint | 1,763 MB | 1,689 MB |
| Decode | 92.8 tok/s | 93.5 tok/s |

The [driver](LongPrefill.swift) ran three 32,640-token prompts twice with reversed order on the M5 Air, on AC with Low Power Mode off. Each session included the same 1,024-token warmup. The NVFP4 output head, INT8 full cache and FP32 sliding cache were identical. All twelve replies in this comparison matched the archived 128-token digests. The median within-pair reductions were 3.42% for prompt processing and 4.22% for peak memory. Memory fell in all six pairs. Prompt time fell in five, with the first incident handoff 1.93% slower. Thermal state moved from nominal to fair. Decode uses the same kernels and showed no consistent gain.

The [first implementation](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/banded-first.csv) also reduced memory but its median paired prompt time rose 1.41%. The revised shader specializes the causal mask for full history and computes independent maxima before the ordered softmax sum. To replay the first candidate on the same Swift code, apply [initial-band.patch](initial-band.patch) to a temporary copy of the revised MetalEngine source using `git apply --unidiff-zero` before building.

[CheckPrefill.swift](CheckPrefill.swift) checks 300 causal and sliding cases, including 88 byte comparisons of segmented attention against a single pass. Cases include a one-token spill into a new band, partially occupied query groups and a guard region after the valid outputs.

**Alternating chunks.** [Two independent workers](ChunkPairs.swift) loaded one model each and took turns after every 512 input tokens, reversing order at each step. Both processed all three prompts with a partial last chunk, one warmup per worker and a fresh session for each prompt. The [192 paired measurements](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/banded-chunks.csv) required identical session lengths and byte-identical FP32 logits for the last row of every chunk. The full vocabulary was read each time, with hashing and interprocess communication outside the timers. This diagnostic has extra prediction calls and two resident models. Use the fresh sessions above for latency and peak memory.

Total timed work fell from 54.285 to 54.102 seconds (0.34%). The first 4,096 tokens ran 0.50% faster, the next 12,288 ran 1.27% slower, and the remainder ran 1.19% faster. The repeatable benefit is lower memory. The speed improvement depends on workload and run order.

### Earlier grouped prefill

On the M5 Air, all six [paired runs](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/long-prefill.csv) finished prefill sooner with four query heads per threadgroup. Median time fell from 17.02 to 15.79 seconds. The paired reductions ranged from 2.6% to 9.4%, with a median of 7.2%. All 12 replies matched the archived 128-ID digests. The largest process footprint was 1,767 MB before and 1,767 MB after.

| 32,640-token input | First pair, seconds | Reverse pair, seconds |
|---|---:|---:|
| Incident handoff | 16.09 → 14.71 | 17.18 → 16.11 |
| Code review | 16.56 → 15.01 | 18.61 → 17.94 |
| Fiction analysis | 16.86 → 15.47 | 19.55 → 19.04 |

Both columns show previous → grouped. The second round reversed execution order within each pair. The Mac ran on battery with Low Power Mode off. Reported thermal state went from nominal to fair. Warm runs slowed in both builds. These three repeated prompts give limited evidence for other workloads.

The [driver](LongPrefill.swift) starts a fresh process per measurement and excludes model loading, an initial 1,024-token warmup and session allocation. It times the first 32,639 IDs with no prefix reuse, then supplies the last input ID to prepared decode. First ID includes both steps. Decode rate covers the next 127 intervals. Peak is the process lifetime high-water mark in decimal MB. Both builds use the default projection layout, NVFP4 head, INT8 full cache and FP32 sliding cache. The change applies only to prefill. Median decode was 92.1 versus 90.9 tokens/s.

Four SIMD groups now visit the same key and value tiles for four adjacent query heads. Each group keeps the running row maximum and denominator in registers. Only fully visible tiles skip per-element mask checks. The two-lane summation order and FP16 probability conversion stay fixed. [CheckPrefill.swift](CheckPrefill.swift) compares 300 causal and sliding configurations byte-for-byte, including a six-head layout with a partial group. Five additional cases compare every output to an independent calculation with uniform attention, a known gate and linearly increasing values.

### Earlier grouped prefill answer checks

The [results](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/long-answers.csv) record one digest per identical pair of greedy outputs. The replay requires matching token IDs and session length before scoring. The [seven regressions](../../long-context/README.md) use the original split between the document and follow-up question. Both builds passed three. The code review named the wrong package, the superseded decision returned the wrong gate, the missing-evidence reply invented a key, and the format test returned Python instead of the requested JSON. The longer responses are checked for required facts only.

The [40 development controls](long_prefill.py) move a record to the beginning, middle or end, change its value or omit it. They cover routing tags, API names, desk-to-owner lookups and Unicode room names. Eight prefix lengths span 511 to 8,193 IDs. Each comparison uses the same question, and only the scorer sees the expected answer. The cases are related and recorded as seen. Each short response must match the expected value exactly after trimming outer whitespace.

| Development control | Full context, both builds | Original document mode | With field selection |
|---|---:|---:|---:|
| Early | 6/8 | 4/8 | 8/8 |
| Middle | 8/8 | 6/8 | 8/8 |
| Late | 6/8 | 6/8 | 8/8 |
| Changed value | 6/8 | 4/8 | 8/8 |
| Missing value | 0/8 | 1/8 | 8/8 |

Document mode uses retrieved passages, separate instructions and a BF16 output head. Full-context generation uses the NVFP4 head. Only compare the two document columns to evaluate the retrieval changes. The original answerer missed the linked owner in all eight answerable desk cases and sometimes accepted a different subject’s value.

[Per-case results](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/attention/document-lookup.csv) compare the executable saved before field selection with the revised release build. Both received the same document requests. The revised path found the answer in all 32 answerable controls and returned UNKNOWN without generation on all eight omissions. The [additional linked-record suite](../../regression/linked-documents.json) went from 7/12 to 12/12 and the [original versioned lookups](../../regression/documents.json) stayed at 8/8. The [archive replay](../../long-context/README.md#optional-document-qa) passed its 22 scoring checks in both builds. These cases are known development and regression inputs. They do not measure general hallucination rates or change the full-context scores.

To replay only the 40 controls, run the following in a fresh output directory. The scorer exits nonzero on a mismatch. To reconstruct the old answerer, apply [the reverse patch](../historical/document-lookup.patch) with `git apply --unidiff-zero` from a temporary copy of `Sources/MetalEngine` outside the checkout before building that copy.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/document-controls.XXXXXXXX")
swift build -c release -j 3 --product lfm3-check
.venv-ref/bin/python -B evals/m5-air/attention/long_prefill.py "$out" documents
python3 -B evals/check.py development "$out/documents.json" "$out/doc-check"
```

### Replay the full comparison

Use the installed LFM3 Omni checkpoint and the Python environment from [the evaluation setup](../../requirements-macos.txt). Run the following from the checkout root. Both temporary copies undo [feed-forward fusion](../ffn/README.md). Only the reference undoes banded attention for the comparison against grouped attention. To reproduce the earlier grouped comparison, reverse banded attention in both copies and apply `long-prefill.patch` only to the reference. Each executable reads its own adjacent shader bundle. The document scorer returns 1 when answers fail. Confirm that it wrote a score file before summarizing.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/long-prefill.XXXXXXXX")
mkdir "$out/ref" "$out/after"
patches="$PWD/evals/m5-air/historical"
for arm in ref after; do
  cp -R Package.swift Sources "$out/$arm/"
  (cd "$out/$arm/Sources/MetalEngine" && git apply --unidiff-zero "$patches/prefill-swiglu.patch")
done
(cd "$out/ref/Sources/MetalEngine" && git apply --unidiff-zero "$patches/banded-prefill.patch")
a=evals/m5-air/attention
for arm in ref after; do
  root="$out/$arm"
  swift build --package-path "$root" -c release -j 3 --target MetalEngine -Xswiftc -enable-testing
  b="$root/.build/release"
  cp -R "$b/MetalEngine_MetalEngine.bundle" "$out/$arm/"
  swiftc -O -swift-version 6 -I "$b/Modules" "$a/LongPrefill.swift" \
    "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/$arm/measure"
  swiftc -O -swift-version 6 -I "$b/Modules" "$a/ChunkPairs.swift" \
    "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/$arm/chunks"
  swiftc -O -swift-version 6 -I "$b/Modules" evals/long-context/benchmark.swift \
    "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/$arm/quality"
done
.venv-ref/bin/python -B "$a/long_prefill.py" "$out" speed
.venv-ref/bin/python -B "$a/long_prefill.py" "$out" chunks
.venv-ref/bin/python -B "$a/long_prefill.py" "$out" quality
swift build -c release -j 3 --product lfm3-check
.venv-ref/bin/python -B "$a/long_prefill.py" "$out" documents
python3 -B evals/check.py development "$out/documents.json" "$out/doc-check" || test -f "$out/doc-check/score.json"
.venv-ref/bin/python -B "$a/long_prefill.py" "$out" summary
```

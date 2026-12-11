# Share INT8 keys and values across query heads on the M5 Air

This December 13, 2026 experiment changes a dispatch decision in [LFM3GPU.swift](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift). For 257 through 8,191 visible positions on Apple GPU family 10 with 16 query heads and four INT8 KV heads, each group now evaluates four queries. This uses the existing [grouped shader](../../../Sources/MetalEngine/Shaders/lfm3_gqa.metal). The 8,192+ path already shared all four. The 256-and-under path keeps the original dispatch because too few groups are available to keep the GPU busy in several short cases. The change preserves the tile sizes, accumulation order, cache representation and allocation. Only split attention changes. The long multi-token TensorOps prefill path is separate.

## Prepared replies

| Input length | tok/s before → after | GPU mJ/token before → after | p95 token gap before → after |
|---:|---:|---:|---:|
| 4,096 | 108.73 → 110.53 | 101.65 → 96.06 | 9.55 → 9.46 ms |
| 7,936 | 101.38 → 105.33 | 99.20 → 91.29 | 10.71 → 10.24 ms |

The throughput gains were 1.66% (descriptive 95% interval 1.22–1.95%) and 3.89% (3.29–4.50%). Estimated GPU energy per token fell 5.50% (5.34–5.70%) and 7.97% (6.90–9.05%). All six prompt/length combinations improved in pooled throughput. Code review at 4,096 had a small p95 regression from 9.59 to 9.77 ms and its throughput interval included a tie. The first length finished at nominal thermal state. At 7,936, 46 of 48 trials finished at fair. Do not treat the two lengths as a controlled thermal comparison.

The M5 Air was on AC with Low Power Mode off. Both arms used the default NVFP4 head, INT8 full KV and FP32 sliding KV without paired rows. The release experiment build switched between original (0) and grouped (1) in-process. For each length we took token suffixes from [three known prompts](../../long-context/manifest.json), prefetched all but the last ID and restored the mutable state and position before every reply. Each layout had one excluded warmup and eight measured 128-ID greedy replies per prompt. Consecutive pairs reversed order in two-round blocks. The 4,096 case crosses the change from 64 to 256 positions per tile after the first prediction. The longer case stays below 8,192 throughout. These suffixes measure performance and ID stability, not comprehension of truncated source text.

Throughput is predictions divided by summed Swift generation times, including first prediction but excluding cache restoration and initial prefill. The nearest-rank p95 pools the 127 within-reply gaps. We resample 5,000 times in two-round blocks within each prompt using the [energy scorer](../energy/score_energy.py). Time-adjacent blocks share load and thermal history. All measured trials count. The [4,096](mid.jsonl) and [7,936](upper.jsonl) replies matched the [saved IDs](ids.json) exactly. The shorter input also matched the earlier [profile](../profile/rows.jsonl). Fresh release sessions reproduced all 128 IDs for every combination of the three prompts and three lengths (4,096, 7,936 and 32,640). The 32,640 comparisons used the earlier profile digests. These nine checks cover 1,152 predictions. The standalone grouped-kernel check matched every partial and statistic at 25 lengths.

Device-wide GPU mJ come from the IOReport GPU energy counter around each reply, with a maximum difference of 0.11 ms between the bracket timer and Swift. Other apps can contribute. Device DRAM energy per token was 39.80 → 39.71 and 40.98 → 40.62 mJ. Four queries sharing a single vector load remove three of four logical requests for that vector. Memory caches can service duplicate requests. There is no claim of 75% lower physical bandwidth or reduced peak memory.

## Kernel screen

[Raw dispatch times](micro.csv) cover 32 input lengths with seeded input and real INT8 pack kernels, 128 threads per group and the same tile sizes as the runtime. A warmup compared every byte of partial results and softmax statistics for the alternatives at each length. Twelve timed rounds rotated and reversed layout order. Times are GPU microseconds per first-stage dispatch averaged within the command buffer. They exclude the final reduction. The same allocation is reused, so cache behavior can differ from real generation.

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

Payload per vector including scales fell from 136 to 72 bytes, or 204 to 108 MiB across a full 32,768-position cache. The test kept the INT8-sized buffer allocations. This says nothing about process memory saved. Under the same synthetic inputs and 512-position tiles, [20 alternating pairs](bits.csv) of 24 grouped dispatches each gave medians of 283.39 μs for INT8 and 281.20 μs for INT4. INT4 won 12 of 20 pairs. The much smaller payload did not produce a comparable reduction in kernel time.

The separate quality screen uses [the archived prompt splits](../../long-context/manifest.json), including the full follow-up turn. Both formats ran through the same compiled benchmark and original dispatch policy with distinct shader bundles. One greedy answer per format, per case. Scores use the existing expected strings or exact answer as defined in the fixture. Timing fields here are diagnostic only. The run order varied, some development work overlapped and some replies are very short. The 4-bit shader stays outside the release build.

[Recorded answers](precision.jsonl) score **3/7 for both formats**. Both passed incident handoff, fiction analysis and the document join. Both failed code review, the superseded decision, missing evidence and structured output. On missing evidence, both returned `AMBER-8773` instead of `UNKNOWN`. The raw model ran without the opt-in document verification policy. Four of seven output sequences differed between precisions. The scores are too limited to establish quality equivalence.

```sh
python3 -B evals/long-context/run.py score evals/m5-air/attention/precision.jsonl
```

## Multimodal prefill parity

[CheckPrefill.swift](CheckPrefill.swift) compares the current GPU kernels against the versions immediately before the prefill changes. Run it on an M5 with Metal 4 support. It needs no checkpoint. The reference patch is applied only in a temporary directory.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/check-prefill.XXXXXXXX")
cp -R Sources/MetalEngine "$out/reference"
patchfile="$PWD/evals/m5-air/historical/prefill.patch"
(cd "$out/reference" && git apply --unidiff-zero "$patchfile")
swiftc -O evals/m5-air/attention/CheckPrefill.swift -o "$out/check"
"$out/check" "$out/reference" Sources/MetalEngine
```

- **Vision attention** visits neighboring query tiles for the same head and masks only a partial key tile. The test covers 1 through 8,160 patches with nonzero padding to detect leakage.
- **Causal convolution** divides each channel into strips. Only the first strip uses the old history, and it is the only writer of new history. The check carries that state across thirteen successive chunks at two kernel lengths and compares both outputs and history after each dispatch.
- **NVFP4 projections** use a deeper K block for four SIMD groups when the width divides evenly. Three groups can share weights on other complete tile sets. The check covers both group changes at the FFN widths and the narrower key/value projection.

The check requires identical output bytes for these synthetic inputs. End-to-end checks still need the real checkpoint, processor and prompts.

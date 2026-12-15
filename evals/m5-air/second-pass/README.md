# M5 execution benchmarks

[Benchmark suite](../../benchmarks/) · [Toolchain and checkpoint](../repro/) · [Measurement results](../)

| Benchmark | What it checks |
|---|---|
| [Continuous batching](http/) | Four HTTP streams, long-prompt admission, cancellation and queue pressure |
| [Visual features](features/) | Session isolation, repeated questions, cold misses and cache limits |
| [Batched INT8 attention](batch/) | Cache reads and decode performance as active requests change |
| [Block-wise attention](blocked/) | Online softmax variants and packing estimates |
| [Vocabulary projection](head/) | Fused NVFP4 projection and greedy selection |
| [Last-layer prefill](tail/) | Skipping unused rows while preserving next-turn logits |
| [Command submission](submit/) | CPU encoding, GPU gaps and wall time with Metal 4 |
| [GPU-resident generation](resident/) | Queued decoding, stop handling, cancellation and sustained performance |

## Isolated kernel checks

[Run the scorer](score.py) with `python3 -B evals/m5-air/second-pass/score.py`. For new measurements, run `bash evals/m5-air/second-pass/replay.sh` from the checkout root with the local checkpoint. The script builds a testable copy in Scratch.

- [Distributed softmax](Lanes.swift) tests two seeded inputs across eight lengths. The distributed variant improved at 4K and 8K but lost at 32K. [First run](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/lanes-a.csv) · [Second run](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/lanes-b.csv)
- [Lossless cache packing](KV.swift) checks three real 32K prompts. Grouping channels before compression saved about 10% of payload. The measurement excludes online decompression. [Cache sizes](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/kv.csv) · [Analysis](kv.py)
- [Overlapping dispatches](Overlap.swift) pairs prefill with other GPU work in both submission orders. The 256-row prefill paired with 32K attention improved in both orders across both runs. [First run](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/overlap-a.csv) · [Second run](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/overlap-b.csv)

## Direct cooperative input

Keep staging unpacked weights in threadgroup memory. Direct input was slower for all six projections and sizes. All 1,224 timed outputs, including padded rows, matched the staged control byte for byte.

| Valid rows | Gate/up staged → direct, ms | Down staged → direct, ms |
|---:|---:|---:|
| 127 | 0.723 → 1.149 | 0.350 → 0.515 |
| 247 | 1.279 → 2.307 | 0.694 → 1.119 |
| 512 | 2.465 → 4.548 | 1.348 → 2.769 |

[API probe](Cooperative.swift) · [Compile result](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/cooperative.txt) · [Generator](cooperative.py) · [Harness](../tile-search/Search.swift) · [GPU samples](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/direct.csv)

The [Apple TensorOps session](https://developer.apple.com/videos/play/wwdc2026/330/) informed the API experiment. The device compiled all three cooperative tensor forms. For the timed comparison, a single SIMD group filled the right input directly from the real NVFP4 weights using the cooperative iterator's matrix coordinates. Both paths used BF16 inputs and FP32 accumulators. The staged control lets multiple SIMD groups reuse unpacked weights. This test changes both staging and group geometry. The timing alone cannot establish the cause of the slowdown.

Each cell compares the control median with the **fastest** of 16 direct medians. Tile heights were 32, 64 or 128, widths 16 or 32 and depths 16–128. We rotated and reversed order over 12 timed rounds per configuration after warmup, cycling through layers 5, 12 and 23 with seeded activations. Times cover one GPU command buffer per projection. No model-wide latency gain is inferred.

## BF16 vocabulary selection

A filtered search reproduced the BF16 top token and its FP32 score bits at all 56 positions, including five positions where plain NVFP4 chose another token. It is a promising option for BF16 greedy selection. The current NVFP4 default remains faster.

| Vocabulary projection and selection | Median GPU ms | p95 GPU ms | Median wall ms |
|---|---:|---:|---:|
| Full BF16 | 3.727 | 3.822 | 3.916 |
| Filtered BF16 | 1.429 | 1.977 | 1.643 |
| NVFP4 | 1.117 | 1.151 | 1.308 |

[Setup and residuals](HeadSetup.swift) · [Offline screen](Head.swift) · [Candidate counts](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/head.csv) · [GPU path](Gather.swift) · [Timings and winners](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/gather.csv)

Seven [fixture](../../long-context/manifest.json) prefixes were cut to 64, 127, 256 or 512 IDs in rotation. Each used eight greedy steps with the same INT8 cache. Feeding back the full BF16 winner kept the history fixed across all three arms. These are short prefixes, even though the source fixtures are long. Six rotated and reversed timed orders per position follow an excluded warmup. Each of the 336 comparisons also checked every finite rescored logit against the full BF16 output. Times include reduction and the four suppressed IDs. They exclude offline metadata generation and the decoder body.

For each vocabulary row, bound the dot-product error by summing the products of the input block norm and the corresponding weight residual norm. Store residual norms as FP16 rounded upward. The offline screen adds a floating-point margin based on twice the hidden dimension. Smaller blocks prune more rows at the cost of extra metadata.

| Elements per block | Residual metadata, MB | Median survivors with margin | p95 |
|---:|---:|---:|---:|
| 2,048 | 0.256 | 2,892 | 27,523 |
| 128 | 4.096 | 1,675 | 19,133 |
| 32 | 16.384 | 863 | 10,860 |
| 16 | 32.768 | 572.5 | 6,849 |

Only the whole-row scheme ran on GPU. Compute the NVFP4 winner, rescore it with the original BF16 reduction, then skip rows whose upper estimate falls below that threshold. The input norm includes a 1.0001 multiplier. The GPU dispatch still launches all 128,000 groups and applies suppression at selection. It rescored a median 2,899 rows and a maximum 48,609. This trial requires access to both heads. Incremental memory residency is unmeasured.

The numerical margin is empirical. A general floating-point certificate would have to account for actual Metal reduction, rounding, ties and underflow. This experiment covers greedy top-1 only. Full distributions, free generation, held-out tasks, end-to-end speed and energy still need separate checks.

## Streaming audio encoding

The experimental encoder moved work into the time while a clip was arriving. **Less work remained at the end of longer clips, with greater total processing time.** The table uses 32-token chunks with unknown duration and median wall times in milliseconds.

| Input | Whole clip after arrival | Streaming work remaining | Total streaming work | Tokens ready before finish |
|---|---:|---:|---:|---:|
| 3.96 s speech | 38.07 | 29.36 | 38.85 | 0 |
| Gapped speech | 64.17 | 18.19 | 86.06 | 96 |
| Speech repeated four times | 111.17 | 16.10 | 165.28 | 192 |

[History patch](audio/history.patch) · [Incremental encoder](audio/Stream.swift) · [Checks](audio/Check.swift) · [Oracle](audio/Oracle.swift) · [Hashes](audio/oracle.txt) · [Parity](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/audio/parity.csv) · [Times](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/audio/times.csv)

The stream uses absolute resampling positions, retains 240 samples between STFT windows and carries eight aligned mel frames across the three centered stride-two convolutions. Each layer retains two ShortConv projection rows or the preceding 31 attention positions with absolute rotary positions. On a single final row after prior output, padding and discarding a second causal row keeps the same Accelerate reduction order as the full clip.

All 192 uneven-packet cases matched the mel and final encoder bytes. The inputs covered 12 stored WAVs, 15 boundary lengths, four resampling rates and one repeated clip, each with 8, 16 and 32-token chunks and both duration modes. An unmodified build independently hashed the 12 WAV outputs. Unknown-duration clips are capped at 256 encoder tokens and defer encoder selection until 64 tokens or end of input to respect the offline CPU/GPU choice. The frontend can still run earlier.

Eight measured pairs per timing cell alternated order after one warmup. Simulated 20 ms arrivals use measured per-packet wall time and a serial queue. Each packet finishes at the later of its arrival and the prior completion, plus its processing time. Remaining work includes any backlog and the final flush. The harness retains output for comparison. That timing excludes capture, text decoding, system load and peak memory. Use whole-clip encoding for files already available.

The [production encoder](../../../Sources/MetalEngine/Models/LFM3/Audio/AudioStream.swift) uses incremental encoding. The [CLI tests](../../multimodal/listen.py) compare provisional and final-only modes with whole-file inference. The prototype replay builds the control and patched encoder in separate SwiftPM directories with one code generation partition each. Both must match the 12 stored hashes.

## Reproduce

From the repository root, with Python assertions enabled, score the saved data on any machine.

```sh
python3 -B evals/m5-air/second-pass/greens.py
```

For a new run use the [local checkpoint and toolchain](../repro/README.md) on the M5. The script checks the manifest, tokenizer and fixture digests, builds a disposable release library, and applies the streaming patch only inside the copy. It prints the output directory under `~/Dump/Scratch` and checks the independent audio hashes against the archived build. No downloads or running Ollama service are needed.

```sh
bash evals/m5-air/second-pass/greens.sh
```

### Independent replays

Two additional runs of the encoder, projection and blocked-attention checks are available in Git history. To rescore them from a clone containing `b942557`, run the following from the checkout root.

```sh
e=evals/m5-air/second-pass
out=$(mktemp -d "$HOME/Dump/Scratch/metal-replays.XXXXXXXX")
git show b942557a59806256f9ea1a4a624ca116a84a4680:"$e/replays.tar.gz" | tar -xzf - -C "$out"
for run in "$out"/run1 "$out"/run2; do
  python3 -B "$e/greens.py" "$run"
  python3 -B "$e/blocked/score.py" "$run/blocked/first.csv" "$run/blocked/second.csv"
  cmp "$e/blocked/per-matrix.json" "$run/blocked/per-matrix.json"
done
```

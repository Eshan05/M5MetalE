# Fresh 32K code review on the M5 Air

MetalEngine finished **2.47 seconds sooner on average**. It returned the first token and finished the 128-token response sooner in all six pairs. The lead ranged from 1.82 to 2.88 seconds. A lower first-token delay accounted for 1.89 seconds of the average lead.

| Six repeats each | MetalEngine | MLX-VLM |
|---|---:|---:|
| Median time to first token | 14.54 s | 16.37 s |
| Mean time to first token | 14.48 s | 16.37 s |
| Mean remaining time through delivery | 1.35 s | 1.93 s |
| Mean total time | 15.83 s | 18.30 s |
| Total time range | 15.26–16.20 s | 17.95–18.56 s |
| Pooled decode | 94.21 tok/s | 66.20 tok/s |
| Largest worker footprint | 1.63 GB | 5.04 GB |

[Each trial and its output](trials.jsonl) · [Scorer](score.py) · [Runner](compare.py) · [Original comparison](../../../docs/PERFORMANCE.md#text-generation-against-mlx-vlm)

## Scope and controls

- The release build at `339a0e9` ran on the 24 GB M5 MacBook Air with macOS 26.6, Swift 6.3.3 and Python 3.12.16, on AC with Low Power Mode off. macOS reported nominal thermal state until the last pair, which ended at fair. The mean lead was 2.66 s with MetalEngine first and 2.27 s with MLX-VLM first.
- The input is the same [code-review excerpt](../../../docs/PERFORMANCE.md#prompts) as the earlier two pairs. One user turn, no prompt reuse, greedy generation. The Swift tokenizer produced the same 32,585 input IDs as the archived MLX-VLM run. The two engines returned different answers. Each reproduced its own earlier text in every run. The fixed 128-token budget cuts both reviews short. This measures speed on one prompt, with no scoring of review quality.
- Both ran the same NVFP4 base checkpoint from the [pinned manifest](../../long-context/manifest.json). MetalEngine used the CLI defaults for text including the NVFP4 head, INT8 full cache and FP32 sliding cache. MLX-VLM 0.8.4 on MLX 0.32.5 used its native BF16 head and cache. The results compare these runtime configurations. They cannot isolate one kernel change.
- Each request used a fresh process with one unrelated 12-token warmup. Pairs alternated order. All timed trials are included. Time starts after warmup and includes the request adapter, prompt processing and output delivery. First token uses the CLI stream clock or MLX-VLM generator clock. Decode divides 762 intervals per engine by their summed time, excluding MLX-VLM's final text flush. The extra wall time beyond first token and decode was under 8 ms per trial. The [sampler](../repro/collect.py) records the macOS lifetime physical peak for each inference process, including warmup, in decimal MB. MetalEngine's separate Python client is excluded.
- The six pairs use MLX-VLM's public `stream_generate` interface. The historical adapter uses `generate_step` in a subprocess with explicit token suppression and a different warmup. The two comparisons are reported separately.

## Replay

Score the saved results with `python3 -B evals/m5-air/mlx-vlm-32k/score.py`. To collect fresh trials from the repository root, use the prepared local MLX-VLM environment and LFM3 Omni model directory with the original tokenizer, template and packed weights. The example assumes the local wrapper selects that environment. The new file goes to a separate temporary directory.

~~~sh
swift build -c release --product lfm3-check -j 3
tool="$HOME/Dev/Tools/mlx-vlm"
out=$(mktemp -d)
bench=evals/m5-air/mlx-vlm-32k
HF_HUB_OFFLINE=1 MLX_OMNI_PATH="$tool/models/lfm3-omni" \
  "$tool/run" python -B "$bench/compare.py" > "$out/trials.jsonl"
python3 -B "$bench/score.py" "$out/trials.jsonl"
~~~

## Original driver cross-check

The [two additional pairs](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/mlx-vlm-32k/original-driver.jsonl) used the archived driver unchanged against the current build. MetalEngine completed in **16.52 s** on average versus **18.50 s** for MLX-VLM, a **10.7%** reduction. The two individual comparisons were 16.47 vs 18.80 s and 16.56 vs 18.20 s. Median first-token times were 15.19 and 16.58 s. Pooled decode reached 95.39 and 66.16 tok/s. Both orders favored MetalEngine. Each engine matched its own archived response and all six of its new responses byte for byte.

This control uses the original 12-token magnetic compass warmup. MLX-VLM returns timestamps, generated IDs and prompt IDs through the worker pipe, which counts toward wall time. The local archive is required only for this control. On the measurement machine, use a fresh output directory because the driver creates its own extended results folder. Run from the checkout root. The temporary copy of the driver uses the current directory in place of its original hardcoded path. The historical baseline binary argument is unused for the extended suite.

~~~sh
archive="$HOME/Dev/Data/MetalEngine/text-zRQGCe9E"
control=$(mktemp -d "$HOME/Dump/Scratch/metal-review.XXXXXXXX")
cp "$archive"/{vlm.py,extended.json} "$control/"
sed 's|^root=Path.home().*|root=Path.cwd()|' "$archive/bench.py" > "$control/bench.py"
HF_HUB_OFFLINE=1 "$HOME/Dev/Tools/mlx-vlm/run" python -B "$control/bench.py" \
  "$PWD/.build/release/lfm3-check" extended
~~~

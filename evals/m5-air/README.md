# M5 Air benchmarks

[Run the suite](../benchmarks/) · [Release measurements](rerun-2026-12-14/) · [Measurement methods](../../docs/PERFORMANCE.md) · [Model and tokenizer](../long-context/manifest.json)

The [single-pass measurements](observations.csv) and [client results](details.json) supply the README figures. The sustained chart uses the three archived 15-minute sessions. The other tables and charts here document repeated experiments on earlier builds. The results come from a 24 GB M5 MacBook Air with 10 GPU cores, macOS 26.6 and Swift 6.3.3. Each comparison records its own model settings and timing boundaries.

| Workload | Results and checks |
|---|---|
| Text and concurrency | [Context sweep](context.csv) · [Ollama comparison](rerun-2026-12-14/summary.json) · [MLX-VLM text](mlx-vlm-text.csv) · [32K streaming](mlx-vlm-32k/) · [HTTP batching and admission](second-pass/http/) |
| Conversation reuse | [Paired runs](prefix-cow.csv) · [Logit parity](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/prefix-logits.txt) · [Eviction](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/prefix-overlap.csv) · [Replay](../../agent/README.md#prefix-replay) |
| Images, video and audio | [Paired media](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/rerun-2026-12-14/media.jsonl) · [Visual caching](second-pass/features/) · [Video checks](../multimodal/video.swift) · [Live transcription](../multimodal/listen-latency.md) |
| Sustained decode | [Four-row trials](energy/fused.md) · [Device energy](energy/) · [GPU profile](profile/) |
| Quality | [Long-context tasks](../long-context/) · [Regression sets and scoring](../README.md) |

## Verify the published results

Run these offline checks from the repository root. They compare the README tables and charts with the recorded samples. To measure a new build, use the [benchmark suite](../benchmarks/) or [individual clients](historical/).

~~~sh
python3 -B evals/benchmarks/published.py
python3 -B evals/m5-air/charts.py --check
~~~

The [archive guide](repro/) explains how to regenerate earlier measurements and how to read the original report from Git history.

## Long context

The [seven-case replay](../long-context/) tests both token parity and answer quality. The sustained benchmark repeats a cached fiction prompt, with 127 timed intervals per 128-token reply. It measures decode speed after the prompt is resident.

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

## Same client over HTTP

The [release comparison](rerun-2026-12-14/) used the serial server. The [standalone driver](compare_http.py) starts the checkout’s default server, which now uses continuous batching. For both serving modes and late arrivals, use the [packaged HTTP checks](second-pass/http/).

~~~sh
python3 -B evals/m5-air/compare_http.py "$out/http"
~~~

The [driver](compare_http.py) starts only temporary loopback servers and writes to a new directory. One HTTP client sends identical requests to `/v1/chat/completions` with a 128-token cap, greedy decoding and streamed usage. The timer starts before opening the connection, measures first visible text and ends at the final SSE marker. There are four fresh processes in Metal, Ollama, Ollama, Metal order. Each gets an unscored warm-up and four prompts. Reverse prompt order in the second half. This compares the delivered products with their own templates and caching policies. Check prompt and output counts before treating latency as evidence of faster decoding. This test does not grade the answers.

## Energy per token and per answer

The [energy chart](energy.svg) uses the [single-pass measurements](observations.csv). The earlier repeated study below used separate [text](energy/text.csv) and [media](energy/media.csv) measurements. Each engine ran alone on AC power with Low Power Mode off. Each block started a fresh worker per engine, excluded a separate warmup and used the same prompt order across engines. Engine order varied across blocks.

- **M** is MetalEngine with its default NVFP4 output head for text and BF16 head for media. **V** is MLX-VLM 0.8.4 on MLX 0.32.5. **O** is Ollama 0.40.19. **H** is a separate MetalEngine BF16 text control, excluded from the chart. All used the same LFM3 Omni checkpoint.
- **Text** covers eight blocks of three [prompts](../../docs/PERFORMANCE.md#prompts) with 29, 34 and 2,049 input tokens. Divide each component's summed millijoules by 3,072 generated tokens per engine. Each reply reached 128 tokens. MetalEngine used less combined energy in all eight blocks against both engines. MLX-VLM used less GPU energy alone.
- **Media** covers six blocks of two image tasks and two encodings of the same spoken invoice question. Divide summed millijoules by 1,000 and by 12 replies per engine per category. All 72 responses passed the answer checks. MetalEngine used less combined energy than Ollama in six of six blocks and less than MLX-VLM in four of six. The small media differences against MLX-VLM were within run-to-run variation.

The [macOS IOReport counters](repro/counters.py) estimate device-wide energy during the full request, including prompt processing. The chart sums GPU, DRAM and CPU once each. The duplicate GPU counter is a cross-check. Other processes can contribute. These measurements exclude model loading and do not measure battery drain or wall power.

## Kernel experiments

| Area | Benchmarks |
|---|---|
| Decode and prefill | [Attention and cache precision](attention/) · [Feed-forward projections](ffn/) · [Tile search](tile-search/) · [Vision](vision/) |
| Scheduling and reuse | [Batch sizes and image preparation](sweep/) · [Speculation](speculation/) · [Six prototype comparisons](experiments/) |
| M5 execution | [Metal 4, GPU-resident generation, streaming audio and other comparisons](second-pass/) |

The [CI replay script](../benchmarks/history.sh) checks stored controls separately from newly timed runs.

# MetalEngine

**Fastest and most efficient local multimodal inference for LFM3 Omni in our M5 Air benchmarks.** MetalEngine beat both Ollama and MLX-VLM on average response time and peak memory.

MetalEngine runs text, images, video and speech on Apple Silicon in Swift with custom Metal kernels tuned for the M5. It reads weights directly from your Ollama model store and runs without an Ollama server.

On a **24 GB M5 MacBook Air**, MetalEngine delivered **115.5 tokens/s** in the CLI, **333.8 tokens/s** across four simultaneous requests in the native scheduler and **92.7 tokens/s** over 15 minutes of cached 32K decoding.

[Resuming a cached 32K conversation](#conversation-reuse) took **101 ms** to the first generated event, **156× faster** than processing the conversation again.

[Quick start](#quick-start) · [Benchmarks](#results-on-the-m5-air) · [API](docs/USAGE.md#local-text-api) · [OpenCode](agent/README.md) · [Architecture](#inside-the-engine)

## MetalEngine vs Ollama

Both engines used the same LFM3 Omni checkpoint on the same Mac. The [benchmark suite](evals/m5-air/) pairs MetalEngine with Ollama 0.40.19.

| Workload | MetalEngine | Ollama | Difference |
|---|---:|---:|---:|
| [Image → complete answer](#images-audio-and-memory) | **1.40 s** | 2.76 s | **1.98× faster** |
| [Spoken question + image → complete answer](#images-audio-and-memory) | **1.71 s** | 3.24 s | **1.90× faster** |
| [Largest media process footprint](#images-audio-and-memory) | **2.44 GB** | 4.69 GB | **48% lower** |
| [Streaming text over HTTP](#streaming-text-over-localhost) | **111.6 tok/s** | 84.1 tok/s | **33% higher** |
| [Four concurrent text requests](#text-generation) | **333.8 tok/s** | 261.8 tok/s | **28% higher** |
| [Time to first playable audio](#speech-generation) | **53 ms** | 74 ms | **28% lower** |

**[Live transcription](#live-transcription)** works straight from the microphone with `./metal listen --mic`. The [Ollama 0.40.19 CLI](https://github.com/ollama/ollama/blob/v0.40.19/cmd/interactive.go#L50) accepts WAV files but has no built-in microphone mode that updates the transcript as you speak.

## MetalEngine vs MLX-VLM

MetalEngine delivered the first token and finished the response sooner in **6 of 6 [paired streaming trials](evals/m5-air/mlx-vlm-32k/)** on the same 32K code review. It saved **2.47 seconds per response** on average and used **67.7% less peak worker memory**.

| Streaming · 32,585 input tokens → 128 output tokens | MetalEngine | MLX-VLM | Difference |
|---|---:|---:|---:|
| Median time to first token | **14.54 s** | 16.37 s | **11.2% less time** |
| Mean time to complete response | **15.83 s** | 18.30 s | **13.5% less time** |
| Peak worker memory | **1.63 GB** | 5.04 GB | **67.7% lower** |

The separate [text benchmark](docs/PERFORMANCE.md#text-generation-against-mlx-vlm) covers prompts from 29 to 32,585 tokens.

| LFM3 Omni · 128 output tokens | MetalEngine | MLX-VLM | Difference |
|---|---:|---:|---:|
| Text decode, 29–2,049 input tokens | **103.7 tok/s** | 82.7 tok/s | **25.3% higher** |
| Code review, 2,049 input tokens → 128 output tokens | **1.79 s** | 2.43 s | **26.4% less time** |
| Text decode, 32,585 input tokens | **96.0 tok/s** | 66.5 tok/s | **44.4% higher** |

> [!NOTE]
> [BaseRT](https://github.com/basecompute/baseRT/blob/main/docs/guides/converting.md#supported-architectures) does not currently support LFM3 Omni.

[Benchmark setup, precision controls and per-request results](docs/PERFORMANCE.md#text-generation-against-mlx-vlm)

## Quick start

Use an Apple Silicon Mac with the Command Line Tools and Python 3.10+. The benchmarks used macOS 26.6 and Swift 6.3. If you already have `lfm3-omni:latest` in your Ollama store, skip the download.

```sh
ollama pull lfm3-omni:latest
swift build -c release --product lfm3-check
./metal run "Explain how a GPU hides memory latency."
./metal chat
```

- **Stream text** from a prompt or stdin. Use `--no-stats` for a quiet pipeline.
- **Chat** with up to 32,768 tokens of context. Use `/reset` to clear the conversation and `/exit` to quit.
- **Transcribe speech** with [`./metal listen --mic`](docs/USAGE.md#live-transcription). Follow live drafts and press Return for the final transcript.
- **Benchmark your Mac** with `./metal bench --runs 5 --max-tokens 128`.
- **Connect an application** through the [local chat completions API](docs/USAGE.md#local-text-api) or launch an [OpenCode session](agent/README.md).
- **Ask follow-up questions** about the same image or video with [session-scoped visual caching](docs/USAGE.md#repeat-media).
- **Work with media** by [asking a spoken question about an image](docs/USAGE.md#mixed-requests-and-sampled-video), [analyzing video with synchronized sound](#native-video) or [synthesizing speech](docs/USAGE.md#speech-generation).
- **Query documents** with [source excerpts and identifier verification](docs/USAGE.md#answer-questions-about-a-local-document).

## Results on the M5 Air

[Reproduce and compare](evals/benchmarks/) · [Benchmark data](evals/m5-air/) · [Model digest](evals/long-context/manifest.json) · [Measurement methods](docs/PERFORMANCE.md) · [GPU profile](evals/m5-air/profile/)

### Concurrent requests and repeat media

| MetalEngine feature | Workload | Result |
|---|---|---:|
| [Continuous HTTP batching](evals/m5-air/second-pass/http/#four-simultaneous-clients) | Four clients generating 96 tokens each, including prompt processing | **326 tok/s** combined |
| [Adaptive admission](evals/m5-air/second-pass/http/#late-arrival) | Median longest pause in a streaming reply when a long prompt arrived | **93.4% shorter** (1,369 → 91 ms) |
| [Visual caching](evals/m5-air/second-pass/features/#release-worker) | Median time to first generated token across eight repeated image and video workloads | **19–45% lower** |

`./metal serve` batches requests by default. All four clients saw text within **148 ms** in the packaged HTTP test, down from **2,614 ms** with `--serial`. Adaptive admission splits long prompts into smaller chunks so active replies keep streaming. The [media worker](docs/USAGE.md#repeat-media) can reuse visual features within a session while processing each question and its audio afresh.

### Energy efficiency

On average, MetalEngine used about half as much energy as Ollama to answer questions about images, whether typed or spoken. Measurements include prompt processing across 24 warm text requests, 12 image questions and 12 spoken questions with images per engine.

| Estimated energy savings | vs Ollama | vs MLX-VLM |
|---|---:|---:|
| Per output token | **27.0%** | **15.4%** |
| Per image answer | **52.0%** | **3.5%** |
| Per spoken question with an image | **51.5%** | **4.9%** |

![Estimated GPU, DRAM and CPU energy on the M5 Air. MetalEngine, MLX-VLM and Ollama used 170.73, 201.88 and 233.95 mJ per text token, 15.28, 15.83 and 31.86 J per image answer, and 19.64, 20.65 and 40.48 J per spoken question with an image.](evals/m5-air/energy.svg)

[Energy measurements and methodology](evals/m5-air/README.md#energy-per-token-and-per-answer)

### Streaming text over localhost

With `./metal serve --serial`, MetalEngine finished all eight requests sooner. The same client sent four prompts in both orders and timed each request through delivery of 128 output tokens.

| Warm HTTP request | MetalEngine | Ollama |
|---|---:|---:|
| Median time to first visible text | **46.8 ms** | 55.3 ms |
| Total time for 1,024 output tokens | **9.18 s** | 12.18 s |
| Delivered throughput including prompt processing | **111.6 tok/s** | 84.1 tok/s |

### Text generation

![Four concurrent requests. Aggregate throughput reached 333.8 tokens per second with the NVFP4 head and 272.7 with BF16. Ollama reached 261.8 and 257.1 respectively.](evals/m5-air/batch.svg)

| Workload | MetalEngine | Comparison |
|---|---:|---:|
| Warm CLI, 10 replies per head | **115.5 tok/s** NVFP4 | 88.2 tok/s BF16 |
| Peak CLI worker memory | 1,587 MB NVFP4 | **1,257 MB** BF16 |
| Cached 32K decode, 24 pairs | **94.3 tok/s** prepared | 88.8 tok/s serial |
| Four 128-token replies, NVFP4 head | **333.8 tok/s** | 261.8 tok/s Ollama |
| Four 128-token replies, BF16 head | **272.7 tok/s** | 257.1 tok/s Ollama |
| Four replies of 64, 96, 128 and 160 tokens, BF16 head | **211.3 tok/s** | 198.7 tok/s Ollama |
| Eight OpenCode file tasks, including startup | **11.26 s**, 8/8 passed | 12.23 s, 8/8 passed on Ollama |

The CLI defaults to the NVFP4 output head. Choose `--head bf16` for the checkpoint’s original projection. The [native scheduler](docs/USAGE.md#concurrent-decoding) batches independent requests. The [HTTP server](docs/USAGE.md#continuous-http-batching) runs up to four requests together and accepts [media, speech and document requests](docs/USAGE.md#native-http-requests).

### Conversation reuse

In serial mode, a 64 MiB prefix cache lets MetalEngine resume a long chat after an unrelated question or reuse a shared system prompt. Each cached reply matched its uncached counterpart exactly.

| 32K prompt · mean time to first generated event | Cache off | Cache on | Speedup |
|---|---:|---:|---:|
| Resume a conversation | 15.86 s | **101 ms** | **156×** |
| Reuse a shared system prompt | 16.20 s | **296 ms** | **55×** |

[Two paired runs per workload](evals/m5-air/prefix-cow.csv) · [Cache behavior and replay](agent/README.md#prefix-replay)

### Images, audio and memory

![Full response times and peak memory for six media inputs. MetalEngine used less memory on every input. Both engines misread the printed code.](evals/m5-air/media.svg)

| Workload | MetalEngine | Ollama |
|---|---:|---:|
| Three image questions, mean complete response | **1,396 ms** | 2,758 ms |
| Spoken question over a PNG and JPEG invoice, mean complete response | **1,706 ms** | 3,242 ms |
| Four overlapping spoken-image requests, whole batch | **1.27 s** | 2.35 s |
| Largest process peak | **2,443 MB** | 4,690 MB |
| Largest within-request p95 footprint | **2,377 MB** | 4,690 MB |
| Whole-file transcription, median of three trials | **258 ms** | 302 ms |

MetalEngine used **at least 46.8% less peak memory** across all 12 pairs and **at least 48.3% less p95 memory**. The complete-response averages cover the correctly answered inputs. Both engines missed the OCR case, which remains in the chart and memory results.

### Native video

Ask about what happened, when it happened and what you heard. MetalEngine reads MP4 files directly and uses VideoToolbox for hardware decoding on the M5.

| LFM3 Omni capability | MetalEngine |
|---|---|
| Direct MP4 input | ✅ H.264 and HEVC hardware decoding verified |
| Frame sampling | ✅ Targets 2 fps with 4–384 frames and adaptive resolution |
| Timestamp-aware input | ✅ Playback timestamps identify each frame pair |
| Temporal frame pairing | ✅ Two successive samples share each visual patch |
| Integrated soundtrack | ✅ Synchronized audio with an optional spoken question |

[Run a video query](docs/USAGE.md#video-with-sound) · [Video regression checks](evals/multimodal/video.swift)

### Live transcription

Watch the transcript update as you speak. Press Return to finish. MetalEngine writes drafts to stderr and the final transcript to stdout, so you can save just the result.

```sh
./metal listen --mic > transcript.txt
```

Across four clips replayed at speaking speed, words stabilized **58.3% sooner** and the final transcript arrived **53.3% sooner** after the last audio packet.

| Median latency on the M5 Air | Previous MetalEngine | Current MetalEngine |
|---|---:|---:|
| First draft from stream start | 1.53 s | 1.53 s |
| Word end to stable text | 958 ms | **400 ms** |
| Last audio packet to final transcript | 306 ms | **143 ms** |

Both builds matched all 54 reference words in both passes. A separate [proper-name check](evals/multimodal/listen-names.jsonl) matched **18 of 18** sentences across nine names and two synthetic voices.

[Microphone, PCM and Swift API](docs/USAGE.md#live-transcription) · [Latency measurements and replay instructions](evals/multimodal/listen-latency.md)

### Speech generation

MetalEngine streamed the first playable audio sooner in **24 of 24** paired trials with matched prompts and frame budgets. Compared with Ollama, p95 time to first audio fell **43.4%** and synthesis throughput rose **11.1%**.

![Median and p95 time to first playable audio. MetalEngine delivered the first chunk in 53 ms at the median and 71 ms at p95, compared with 74 and 126 ms for Ollama.](evals/m5-air/speech.svg)

| Speech synthesis | MetalEngine | Ollama |
|---|---:|---:|
| Median time to first audio | **53 ms** | 74 ms |
| p95 time to first audio | **71 ms** | 126 ms |
| Audio generated per second | **5.71 s** | 5.14 s |

### Sustained 32K decoding

The M5 averaged **92.73 tok/s over 15 minutes** with `--four-rows` on a cached 32,640-token prompt. All 652 replies matched the reference token sequence. The run measured decode throughput after prefill.

![Three 15-minute sessions of cached 32K decoding. Pooled rates were 92.73, 85.93 and 55.84 tokens per second.](evals/m5-air/four-row-replays.svg)

| Four-row decoding | 10.07 W | 5.27 W | 2.62 W |
|---|---:|---:|---:|
| Throughput over 15 minutes | **92.73 tok/s** | 85.93 tok/s | 55.84 tok/s |
| First → last minute | 92.27 → 94.78 | 97.86 → 73.78 | 60.94 → 54.03 |
| Final ten minutes | 94.17 tok/s | 81.02 tok/s | 55.11 tok/s |
| p95 token gap, final ten minutes | 11.67 ms | 14.35 ms | 20.27 ms |
| GPU energy per token, final ten minutes | 107.00 mJ | 65.05 mJ | 47.62 mJ |

Each column represents a separate session. Wattage is the [measured device-wide GPU average](docs/PERFORMANCE.md#four-row-layout) over the final ten minutes. See the [long-context evaluation](evals/long-context/README.md) for answer quality and prompt processing times.

## Inside the engine

- **[Metal kernels](Sources/MetalEngine/Shaders/)** share unpacked NVFP4 weights across SIMD groups and [fuse vision projections with SwiGLU](evals/m5-air/vision/#fused-vision-feed-forward-layer) using Metal 4 TensorOps.
- **[Long-context decoding](Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift)** combines an INT8 full-attention cache with FP32 sliding attention and overlaps CPU command encoding with GPU execution.
- **[Continuous batching](Sources/MetalEngine/Scheduling/ContinuousBatch.swift)** shares weight projections across active requests while keeping each sequence’s attention and convolution state independent.
- **[Multimodal inference](docs/USAGE.md#mixed-requests-and-sampled-video)** projects audio and visual features into the language model. Streaming vision attention supports up to 8,192 prepared patches on supported hardware.
- **[Speech synthesis](docs/USAGE.md#speech-generation)** overlaps Metal inference for the next frame with CPU synthesis of the current waveform.

[Engine source](Sources/MetalEngine/) · [Source layout](docs/USAGE.md#source-layout) · [Kernel self-check](docs/USAGE.md#kernel-self-check) · [Evaluation suite](evals/README.md) · [Reproduce the benchmarks](evals/m5-air/historical/)

## License

MetalEngine is licensed under the [Apache License 2.0](LICENSE). Model weights and third-party materials retain their own licenses, including the [Python source used in the long-context evaluations](evals/long-context/PYTHON-LICENSE.txt).

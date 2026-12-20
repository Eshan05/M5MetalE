<div align="center">

# MetalEngine

<!-- decode-figure -->
![LFM3 Omni decode speed across eight context lengths on the M5 Air for MetalEngine, MLX-VLM, Ollama and llama.cpp](evals/m5-air/overview.svg)
<!-- /decode-figure -->

**Local multimodal inference for LFM3 Omni on Apple Silicon.** <br />On the M5 MacBook Air, MetalEngine recorded the highest decode rate in **all eight decode tests** against Ollama, MLX-VLM and llama.cpp in the [archived comparisons](docs/PERFORMANCE.md#archived-comparisons).

<hr />

</div>

Run text, images, video and speech with Swift and custom Metal kernels tuned for the M5. MetalEngine reads weights directly from your Ollama model store and runs without an Ollama server.
[Quick start](#quick-start) · [Latest benchmark report](evals/m5-air/releases/2026-12-17-protocol-v4/summary.md) · [EmbeddingGemma 2](docs/USAGE.md#embeddings) · [EG2 benchmarks](evals/EMBEDDINGS.md) · [Evaluation guide](evals/README.md#embeddinggemma-2-on-m5) · [Benchmarks](#results-on-the-m5-air) · [API](docs/USAGE.md#local-text-api) · [OpenCode](agent/README.md) · [Architecture](#inside-the-engine)

- **32K text** · 97.5 tok/s after processing a 32,585-token code prompt in the original three-engine run.
- **Concurrent HTTP** · 325.3 tok/s across four clients in one synchronized burst.
- **Speech and video** · Stream draft transcripts, synthesize speech and ask questions about MP4 video with synchronized audio.

## Results on the M5 Air

<!-- verified-results -->
<!-- /verified-results -->

**Archived comparisons.** On a 24 GB M5 MacBook Air, MetalEngine generated **128 tokens on the 32K code prompt in 15.23 s** using **1.63 GB** of peak memory. That’s **20.43 s sooner than Ollama**. The test measured a fixed output budget. It did not grade the review.

Each column compares engines within the same run. Both MLX-VLM columns use a separate precision run. The benchmark workers differ from the v0.1.0 download. [Measurement details](docs/PERFORMANCE.md#archived-comparisons) · [Release protocol](evals/benchmarks/PROTOCOL.md)

| MetalEngine vs. | Ollama | MLX-VLM BF16 | MLX-VLM NVFP4 + Q8 | [llama.cpp](docs/PERFORMANCE.md#llamacpp) |
|---|---:|---:|---:|---:|
| Decode at 256 tokens | 1.36× | 1.43× | 1.09× | 1.40× |
| Decode at 32K | 1.42× | 1.83× | 1.55× | 1.50× |
| 2K review · 128 tokens | 1.74× | 1.45× | 1.28× | 1.42× |
| 32K review · first text | 2.43× | 1.40× | 1.43× | 1.33× |
| [32K review](docs/PERFORMANCE.md#decode-speed-by-context-length) · 128 tokens | 2.34× | 1.43× | 1.44× | 1.34× |
| [Image question](#images-audio-and-memory) | 2.24× | 1.02× | 1.02× | 1.57× |
| [Spoken question + image](#images-audio-and-memory) | 2.50× | 1.14× | 1.14× | 1.71× |
| 32K review · [peak footprint](docs/PERFORMANCE.md#memory-accounting) | 60% less | 68% less | 76% less | 151% more |
| Media · [peak footprint](docs/PERFORMANCE.md#memory-accounting) | 60% less | 65% less | 67% less | 43% more |
| Text energy per token | 34% less | 15% less | 16% less | 36% less |

Against llama.cpp, MetalEngine used **37% less resident memory at 32K** and **38% less on media**. [How macOS counts mapped weights](docs/PERFORMANCE.md#memory-accounting)

<details>
<summary>Full measurements</summary>

**MetalEngine vs. Ollama and MLX-VLM**

The three-engine run measured 15.23 s against MLX-VLM’s 18.02 s at 32K. The precision run below measured 17.21 s against 24.64 s for MLX-VLM BF16. Each table keeps its own MetalEngine measurement.

| Workload | MetalEngine | Ollama | MLX-VLM BF16 |
|---|---:|---:|---:|
| Decode at 256 tokens | **118.0 tok/s** | 86.8 tok/s | 78.6 tok/s |
| Decode at 32K | **97.5 tok/s** | 68.6 tok/s | 59.3 tok/s |
| 2K review · 128 tokens | **1.87 s** | 3.25 s | 2.36 s |
| 32K review · first text | **13.92 s** | 33.81 s | 15.88 s |
| 32K review · 128 tokens | **15.23 s** | 35.66 s | 18.02 s |
| Image question | **1.06 s** | 2.37 s | 1.09 s |
| Spoken question + image | **1.32 s** | 3.29 s | 1.50 s |
| 32K review · peak memory | **1.63 GB** | 4.05 GB | 5.04 GB |
| Media · peak memory | **1.89 GB** | 4.69 GB | 5.24 GB |
| Text energy per token | **163.3 mJ** | 246.0 mJ | 203.8 mJ |

MetalEngine started streaming **1.96 s sooner than MLX-VLM** and finished **2.80 s sooner than MLX-VLM** on the 32K review. Across six media requests, it used **60% less peak worker memory than Ollama** and **64% less than MLX-VLM**.

**MLX-VLM precision comparison**

| Workload | MetalEngine | MLX-VLM BF16 | MLX-VLM NVFP4 + Q8 |
|---|---:|---:|---:|
| Decode at 256 tokens | 120.6 tok/s | 84.6 tok/s | 111.1 tok/s |
| Decode at 32K | 93.9 tok/s | 51.2 tok/s | 60.6 tok/s |
| 2K review · 128 tokens | 1.64 s | 2.37 s | 2.10 s |
| 32K review · first text | 15.86 s | 22.16 s | 22.72 s |
| 32K review · 128 tokens | 17.21 s | 24.64 s | 24.81 s |
| Image question | 1.01 s | 1.03 s | 1.04 s |
| Spoken question + image | 1.28 s | 1.46 s | 1.46 s |
| 32K review · peak memory | 1.63 GB | 5.04 GB | 6.84 GB |
| Media · peak memory | 1.89 GB | 5.45 GB | 5.71 GB |
| Text energy per token | 168.9 mJ | 198.9 mJ | 201.7 mJ |

**[llama.cpp · NVFP4](docs/PERFORMANCE.md#llamacpp)**

| Workload | MetalEngine | llama.cpp |
|---|---:|---:|
| Decode at 256 tokens | 120.3 tok/s | 86.2 tok/s |
| Decode at 32K | 97.7 tok/s | 65.3 tok/s |
| 2K review · 128 tokens | 1.64 s | 2.33 s |
| 32K review · first text | 14.54 s | 19.32 s |
| 32K review · 128 tokens | 15.84 s | 21.26 s |
| Image question | 0.90 s | 1.40 s |
| Spoken question + image | 1.30 s | 2.23 s |
| 32K review · peak footprint / RSS | 1.63 GB / 1.28 GB | 0.65 GB / 2.05 GB |
| Media · peak footprint / RSS | 1.89 GB / 1.69 GB | 1.32 GB / 2.73 GB |
| Text energy per token | 155.0 mJ | 240.9 mJ |

[Memory figures](docs/PERFORMANCE.md#memory-accounting) show peak macOS footprint / sampled peak resident memory (RSS).

[Measurements](evals/m5-air/observations.csv) · [MLX-VLM configurations](docs/PERFORMANCE.md#mlx-vlm-q8) · [llama.cpp results](evals/m5-air/llama-cpp.csv) · [Build and model hashes](evals/m5-air/observations.json) · [Method](docs/PERFORMANCE.md)

</details>

> [!NOTE]
> [BaseRT](https://github.com/basecompute/baseRT/blob/main/docs/guides/converting.md#supported-architectures) does not currently support LFM3 Omni.

## Quick start

**Compatibility** · Apple Silicon (arm64) and Python 3.10+ on your PATH as `python3`. The full multimodal workflow was tested on an M5 MacBook Air running macOS 26.6. [Hardware and software requirements](docs/USAGE.md#compatibility)

### Download the CLI

From [GitHub Releases](https://github.com/Eshan05/M5MetalE/releases), download **MetalEngine-macos-arm64.tar.gz** and **MetalEngine-macos-arm64.tar.gz.sha256** into the same folder. The prebuilt CLI runs without Xcode, Command Line Tools or additional Python packages.

> [!IMPORTANT]
> The CLI is **unsigned for distribution**. It has an ad hoc signature only, with no Developer ID signature or Apple notarization. macOS may block it on first launch. See [Apple’s guidance](https://support.apple.com/en-us/102445).

In Terminal, open the download folder and verify the archive before extracting it.

```sh
shasum -a 256 -c MetalEngine-macos-arm64.tar.gz.sha256 &&
  tar -xzf MetalEngine-macos-arm64.tar.gz &&
  cd MetalEngine
```

<details>
<summary>Build from source instead</summary>

Install Apple’s Command Line Tools with `xcode-select --install` if needed. From the repository root, build the CLI worker with Swift (tested with Swift 6.3).

```sh
swift build -c release --product lfm3-check
```

</details>

### Run LFM3 Omni

The model weights are a separate download. If you already have `lfm3-omni:latest` in your local Ollama store, skip the first command. Once downloaded, the model runs without an Ollama server.

```sh
ollama pull lfm3-omni:latest
./metal run "Explain how a GPU hides memory latency."
./metal chat
```

- **Stream text** from a prompt or stdin. Use `--no-stats` for a quiet pipeline.
- **Chat** with up to 32,768 tokens of context. Use `/reset` to clear the conversation and `/exit` to quit.
- **Transcribe speech** with [`./metal listen --mic`](docs/USAGE.md#live-transcription). Follow live drafts and press Return for the final transcript.
- **Benchmark your Mac** with `./metal bench --runs 5 --max-tokens 128`.
- **Connect an application** through the [local chat completions API](docs/USAGE.md#local-text-api) or launch a [Codex or OpenCode session](agent/README.md).
- **Ask follow-up questions** about the same image or video with [session-scoped visual caching](docs/USAGE.md#repeat-media).
- **Work with media** by [asking a spoken question about an image](docs/USAGE.md#mixed-requests-and-sampled-video), [analyzing video with synchronized sound](#native-video) or [synthesizing speech](docs/USAGE.md#speech-generation).
- **Query documents** with [source excerpts and identifier verification](docs/USAGE.md#answer-questions-about-a-local-document).

### Run EmbeddingGemma 2

The prebuilt CLI includes [text, code and image embeddings](docs/USAGE.md#embeddings). On an M5 Mac with macOS 26 or later, download the weights once and run a query without loading LFM3 Omni.

```sh
ollama pull embeddinggemma-2:440m
./metal embed --mode query "How does the request queue work?"
```

For repeated requests, use [`POST /v1/embeddings`](docs/USAGE.md#embeddings) with `./metal serve --embeddings-only`.

## Concurrent requests and repeat media

**Archived measurements** · The following workload sections use the [original benchmark records](docs/PERFORMANCE.md). Each chart identifies its workload.

`./metal serve` batches independent requests by default. Four clients each requested 96 tokens. With continuous batching, **all four saw text within 153 ms**.

| Four HTTP clients | Continuous | Serial |
|---|---:|---:|
| Combined throughput including prompt processing | **325.3 tok/s** | 115.6 tok/s |
| Last client to receive first text | **152.5 ms** | 2,518.7 ms |

When a long prompt arrived mid-reply, [adaptive admission](evals/m5-air/http/#late-arrival) cut the longest pause from **2,595 ms to 255 ms**. It processes the new prompt in chunks so the active reply can keep streaming.

For [follow-up questions about an image or video](docs/USAGE.md#repeat-media), the media worker can reuse visual features within a session. It processes each question and its audio independently. [Repeated media measurements](evals/m5-air/features/#release-worker) cover cache hits, changed files and session isolation.

## Text generation

The native scheduler runs four independent conversations together. The equal-length bursts request 128 tokens each. The mixed burst requests 64, 96, 128 and 160 tokens.

![Aggregate throughput of four simultaneous requests with equal and unequal output lengths](evals/m5-air/batch.svg)

The CLI uses the NVFP4 output head by default. Use `--head bf16` for the original projection. The [native scheduler](docs/USAGE.md#concurrent-decoding) and [speech synthesis](#speech-generation) charts use dedicated Swift clients built from the same engine sources. [Client hashes and measurements](evals/m5-air/details.json)

### Streaming text over localhost

The same client sent four prompts to `./metal serve --serial` and Ollama. Each reply delivered 128 tokens.

| Warm HTTP requests | MetalEngine | Ollama |
|---|---:|---:|
| Median time to first visible text | **68.0 ms** | 95.1 ms |
| Total time for 512 output tokens | **7.17 s** | 7.89 s |
| Delivered throughput including prompt processing | **71.4 tok/s** | 64.9 tok/s |
| Separate OpenCode file tasks, including startup | **7.11 s** · 4/4 passed | 7.61 s · 4/4 passed |

### Conversation reuse

In serial mode, a 64 MiB prefix cache lets a conversation resume after an unrelated question. It can also reuse the shared beginning of two prompts. Each cached reply matched the corresponding uncached reply.

| 32K prompt · time to first generated event | Cache off | Cache on | Speedup |
|---|---:|---:|---:|
| Resume a conversation | 22.69 s | **126 ms** | **180×** |
| Reuse a shared system prompt | 23.39 s | **398 ms** | **59×** |

[Prefix cache and replay](agent/README.md#prefix-replay) · [Continuous HTTP batching](docs/USAGE.md#continuous-http-batching) · [Native HTTP requests](docs/USAGE.md#native-http-requests)

## Images, audio and memory

MetalEngine recorded the lowest maximum worker footprint across these six requests. The two spoken questions use the same invoice in PNG and JPEG. Each engine answered five of six correctly, missing the printed code.

![Response time and peak memory by engine for four image requests and two spoken questions](evals/m5-air/media.svg)

| Largest footprint across six requests | MetalEngine | Ollama | MLX-VLM |
|---|---:|---:|---:|
| Peak worker memory | **1.89 GB** | 4.69 GB | 5.24 GB |
| Within-request p95 | **1.87 GB** | 4.69 GB | 5.23 GB |

## Energy on the M5 Air

![GPU, DRAM and CPU energy by engine for text, image and spoken questions](evals/m5-air/energy.svg)

| Estimated energy savings | vs Ollama | vs MLX-VLM |
|---|---:|---:|
| Per output token | **34%** | **20%** |
| Per image answer | **56%** | **8%** |
| Per spoken question with an image | **59%** | **9%** |

Energy estimates include prompt processing and generation. Text covers 384 output tokens per engine. [Energy measurement](docs/PERFORMANCE.md#archived-comparisons)

## Answer quality

MetalEngine and MLX-VLM each passed 37 of 48 questions, with different misses. Ollama passed 35. All three missed the three RULER variable-tracking cases. Scores count answers that passed the [subset checks](evals/benchmarks/#diagnostic-coverage).

| Diagnostic subset | MetalEngine | Ollama | MLX-VLM |
|---|---:|---:|---:|
| IFEval | 15/16 | 14/16 | 16/16 |
| RULER | 6/9 | 6/9 | 6/9 |
| OCRBench | 9/12 | 9/12 | 9/12 |
| OmniBench | 7/11 | 6/11 | 6/11 |

[Benchmark inventory](evals/INVENTORY.tsv) · [Run the suite](evals/benchmarks/) · [Long-context checks](evals/long-context/) · [Repeated measurements](evals/m5-air/)

## Native video

Ask about what happened, when it happened and what you heard. MetalEngine reads MP4 files directly and uses VideoToolbox for hardware decoding on the M5.

| LFM3 Omni capability | MetalEngine |
|---|---|
| Direct MP4 input | ✅ H.264 and HEVC hardware decoding verified |
| Frame sampling | ✅ Targets 2 fps with 4–384 frames and adaptive resolution |
| Timestamp-aware input | ✅ Playback timestamps identify each frame pair |
| Temporal frame pairing | ✅ Two successive samples share each visual patch |
| Integrated soundtrack | ✅ Synchronized audio with an optional spoken question |

[Run a video query](docs/USAGE.md#video-with-sound) · [Video regression checks](evals/multimodal/video.swift)

## Live transcription

Stream draft text from the microphone with `./metal listen --mic`, or pipe 16 kHz mono PCM into `./metal listen`. The final transcript goes to stdout. The [Ollama 0.40.19 CLI](https://github.com/ollama/ollama/blob/v0.40.19/cmd/interactive.go#L50) accepts WAV files and lacks this live microphone mode.

```sh
./metal listen --mic > transcript.txt
```

Four clips replayed at speaking speed matched all **54 reference words**. A separate name test matched **18 of 18 sentences** across nine names and two synthetic voices.

| Live transcription | Median latency |
|---|---:|
| Start of stream to first draft | **1.52 s** |
| Word end to stable text | **439 ms** |
| Last audio packet to final transcript | **146 ms** |

[Live audio interface](docs/USAGE.md#live-transcription) · [Latency and name checks](evals/multimodal/listen-latency.md)

## Speech generation

MetalEngine streamed the first playable audio sooner on **12 of 12 paired prompts**. The median wait fell **46%**, and MetalEngine generated **4.31 seconds of audio per second**.

![First playable audio at the median and 95th percentile for MetalEngine and Ollama](evals/m5-air/speech.svg)

| Speech synthesis | MetalEngine | Ollama |
|---|---:|---:|
| Median time to first audio | **74.5 ms** | 138.2 ms |
| Longest wait for first audio across 12 prompts | **92.5 ms** | 238.9 ms |
| Synthesis speed relative to playback | **4.31×** | 3.49× |

[Generate speech](docs/USAGE.md#speech-generation) · [Timing samples](evals/m5-air/details.json)

## Sustained 32K decoding

In an earlier 15-minute endurance test, the M5 Air averaged **92.73 tok/s** on a cached 32,640-token prompt with `--four-rows`. All 652 replies matched the reference token sequence. This checks repeatability. The repeated answer contained an unsupported attribution. Each line represents a separate session after prompt processing.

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

[Engine source](Sources/MetalEngine/) · [Source layout](docs/USAGE.md#source-layout) · [Kernel self-check](docs/USAGE.md#kernel-self-check) · [Evaluation suite](evals/README.md) · [Reproduce the benchmarks](evals/benchmarks/)

## License

MetalEngine is licensed under the [Apache License 2.0](LICENSE). Model weights and third-party materials retain their own licenses, including the [Python source used in the long-context evaluations](evals/long-context/PYTHON-LICENSE.txt).

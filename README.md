# MetalEngine

**SOTA local multimodal inference for LFM3 Omni on Apple Silicon.** MetalEngine led all eight decode tests on the M5 MacBook Air, from 256 input tokens through 32K.

![LFM3 Omni decode speed on the M5 Air across eight input lengths](evals/m5-air/overview.svg)

At 32K, MetalEngine decoded **42% faster than Ollama** and **64% faster than MLX-VLM**. With a warm prefix cache, it [resumed a 32K conversation](#conversation-reuse) in **126 ms**.

Run text, images, video and speech with Swift and custom Metal kernels tuned for the M5. MetalEngine reads weights directly from your Ollama model store and runs without an Ollama server.

[Quick start](#quick-start) · [Benchmarks](#results-on-the-m5-air) · [API](docs/USAGE.md#local-text-api) · [OpenCode](agent/README.md) · [Architecture](#inside-the-engine)

## Results on the M5 Air

On a 24 GB M5 MacBook Air, MetalEngine finished a **32K code review in 15.23 s**. It used **60% less peak worker memory than Ollama** and **64% less than MLX-VLM** across six image and spoken-question requests.

| Workload | MetalEngine | Ollama | MLX-VLM |
|---|---:|---:|---:|
| Decode at 256 tokens | **118.0 tok/s** | 86.8 tok/s | 78.6 tok/s |
| Decode at 32K | **97.5 tok/s** | 68.6 tok/s | 59.3 tok/s |
| 32K review → first text | **13.92 s** | 33.81 s | 15.88 s |
| 32K review → complete response | **15.23 s** | 35.66 s | 18.02 s |
| Image → complete answer | **1.06 s** | 2.37 s | 1.09 s |
| Spoken question + image → complete answer | **1.32 s** | 3.29 s | 1.50 s |
| Peak worker memory across six media requests | **1.89 GB** | 4.69 GB | 5.24 GB |
| Text energy per output token | **163.3 mJ** | 246.0 mJ | 203.8 mJ |

> [!NOTE]
> [BaseRT](https://github.com/basecompute/baseRT/blob/main/docs/guides/converting.md#supported-architectures) does not currently support LFM3 Omni.

One warm pass per case with Ollama 0.40.19 and MLX-VLM 0.8.4. The review uses 32,585 input tokens and 128 output tokens. Image times average four cases and spoken-question times average two. [Measurements](evals/m5-air/observations.csv) · [Build and model hashes](evals/m5-air/observations.json) · [Method](docs/PERFORMANCE.md)

### MetalEngine vs Ollama

The two engines read the same LFM3 Omni checkpoint. MetalEngine finished the **32K code review 20.43 seconds sooner** and streamed the first playable audio sooner on **all 12 speech prompts**.

| Workload | MetalEngine | Ollama | Speedup |
|---|---:|---:|---:|
| [32K code review](docs/PERFORMANCE.md#decode-speed-by-context-length) | **15.23 s** | 35.66 s | **2.34×** |
| [Image question](#images-audio-and-memory) | **1.06 s** | 2.37 s | **2.24×** |
| [Spoken question with an image](#images-audio-and-memory) | **1.32 s** | 3.29 s | **2.50×** |

### MetalEngine vs MLX-VLM

On the 32K review, MetalEngine started streaming **1.96 seconds sooner** and finished **2.80 seconds sooner**.

| Code review · 128 output tokens | MetalEngine | MLX-VLM |
|---|---:|---:|
| 2,049 input tokens · complete response | **1.87 s** | 2.36 s |
| 32,585 input tokens · first text | **13.92 s** | 15.88 s |
| 32,585 input tokens · decode rate | **97.5 tok/s** | 59.3 tok/s |
| 32,585 input tokens · peak worker memory | **1.63 GB** | 5.04 GB |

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

## Concurrent requests and repeat media

`./metal serve` batches independent requests by default. Four clients each requested 96 tokens. With continuous batching, **all four saw text within 153 ms**.

| Four HTTP clients | Continuous | Serial |
|---|---:|---:|
| Combined throughput including prompt processing | **325.3 tok/s** | 115.6 tok/s |
| Last client to receive first text | **152.5 ms** | 2,518.7 ms |

When a long prompt arrived mid-reply, [adaptive admission](evals/m5-air/second-pass/http/#late-arrival) cut the longest pause from **2,595 ms to 255 ms**. It processes the new prompt in chunks so the active reply can keep streaming.

For [follow-up questions about an image or video](docs/USAGE.md#repeat-media), the media worker can reuse visual features within a session. It processes each question and its audio independently. [Repeated media measurements](evals/m5-air/second-pass/features/#release-worker) cover cache hits, changed files and session isolation.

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

MetalEngine used the least peak worker memory on **all six inputs**. The two spoken questions use the same invoice in PNG and JPEG. Each engine answered five of six correctly, missing the printed code.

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

Energy estimates include prompt processing and generation. Text covers 384 output tokens per engine. [Energy measurement](docs/PERFORMANCE.md#single-pass-comparison)

## Answer quality

All three engines answered the same 48 questions from four public datasets. Scores count answers that passed the [subset checks](evals/benchmarks/#diagnostic-coverage).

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
| p95 time to first audio | **92.5 ms** | 238.9 ms |
| Synthesis speed relative to playback | **4.31×** | 3.49× |

[Generate speech](docs/USAGE.md#speech-generation) · [Timing samples](evals/m5-air/details.json)

## Sustained 32K decoding

In an earlier 15-minute endurance test, the M5 Air averaged **92.73 tok/s** on a cached 32,640-token prompt with `--four-rows`. All 652 replies matched the reference token sequence. Each line represents a separate session after prompt processing.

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

# MetalEngine

Run **LFM3 Omni on an Apple M5 MacBook Air** with a Swift inference engine and custom Metal kernels. The engine reads the local Ollama checkpoint directly. Chat, stream text to an application, ask questions about images or audio, and synthesize speech without a running Ollama server.

## M5 Air at a glance

Measured on a 24 GB MacBook Air with the same LFM3 Omni checkpoint. The comparisons below use Ollama 0.40.19. Each row links to its workload and timing method.

| Workload | Result | Scope |
|---|---|---|
| [Image and audio memory](#images-audio-and-memory) | **≥47.2% lower peak**, **≥48.4% lower p95** | Process footprint in each of 12 media pairs, including wrong answers |
| [Complete media responses](#images-audio-and-memory) | **1.92× faster** for images, **1.75×** for spoken questions over images | Three correct image cases and two encodings of one invoice. Both engines misread a printed code. |
| [Streaming text](#streaming-text-over-localhost) | **104.4 vs 75.6 tok/s** | Eight warm HTTP requests, including prompt processing and delivery |
| [Four independent requests](#text-generation) | **331.3 vs 256.4 aggregate tok/s** | Two warm bursts per engine, 128 tokens each, via the native scheduler |
| [Speech synthesis](#images-audio-and-memory) | **106 vs 132 ms** to first playable audio | Median of 24 matched pairs. Synthesis ran at 3.20× vs 3.09× real time. |

**How fast at 32K?** The fastest [cached reply](#sustained-32k-decoding) streamed at **99.11 tok/s**. The best [15-minute run](evals/m5-air/energy/fused.md#higher-power-replay-of-the-same-build) averaged **85.93 tok/s**. With a warm start that same binary averaged **55.84 tok/s**. These runs exclude initial prompt processing.

[Results](#results-on-the-m5-air) · [Measurement records](evals/m5-air/) · [GPU profile](evals/m5-air/profile/) · [Media inputs](#mixed-requests-and-sampled-video) · [Speech](#speech-generation) · [OpenCode](#opencode-on-this-mac)

## Quick start

Tested on macOS 26.6 with Swift 6.3, Python 3 and an M5 with 10 GPU cores. Swift compiles the Metal shaders at runtime. Python handles terminal I/O and the loopback API using its standard library. The build uses Swift Package Manager and the Command Line Tools.

The checkpoint must already be in the local Ollama store. If you need it, `ollama pull lfm3-omni:latest` is a separate download. The loader honors `OLLAMA_MODELS` and otherwise reads `~/.ollama/models`. The [benchmark manifest](evals/long-context/manifest.json) pins the tested checkpoint by digest. A later `latest` tag may differ.

```sh
swift build -c release --product lfm3-check
./metal run "Explain the difference between latency and throughput."
./metal chat
./metal bench --runs 5 --max-tokens 128
```

- **Run** accepts a quoted prompt or piped text. Replies stream to stdout. Statistics go to stderr. Use `--no-stats` for a quiet pipeline.
- **Chat** keeps weights and conversation in memory. `/reset` clears the conversation and `/exit` quits. Exact prefix matches can reuse cached tokens. The context budget is 32,768 tokens including the template, history and reply. The engine limits generation to the remaining space. It never silently drops earlier turns.
- **Bench** prints JSON for one excluded warm-up followed by fresh prompt passes with resident weights. Use `--prompt` to change the input. Rates count intervals between streamed tokens, excluding prefill, first token and stop. Short replies can have no measurable interval. The terminal title shows running throughput and worker peak every 32 tokens during interactive generation on compatible terminals.
- **Precision** defaults to the NVFP4 vocabulary projection and INT8 full-attention cache with FP32 sliding attention in all four commands. Add `--head bf16` to retain the checkpoint's original output projection. The NVFP4 body stays the same. Rounding can change answers. The extra quantized projection occupies memory alongside the tied embedding.
- **Four-row projections** are available with `./metal chat --four-rows` on M5. [Paired 32K trials](evals/m5-air/energy/fused.md) measured 5.3% higher pooled throughput and 5.1% less device GPU energy per token. The effect on p95 varied. A subsequent [unpacking change](evals/m5-air/energy/fused.md#packed-weight-unpacking) gained 6.0% in separate short paired tests against the previous four-row implementation. At 32K the [same updated build](evals/m5-air/energy/fused.md#higher-power-replay-of-the-same-build) averaged **85.93 tok/s** over 15 minutes from a nominal thermal start and **55.84 tok/s** from a warm start. Its fastest full reply reached 98.61 tok/s. Keep the default for ordinary use.
- **GPU energy** is an opt-in experiment on M5. Try `./metal chat --paired-rows`. [Two 32K comparisons](evals/m5-air/energy/) measured 6–8% lower device GPU energy per generated token. Speed varied and one prompt had slower p95 token delivery.

`./metal` is local to this checkout. It leaves Apple's `metal` compiler, your PATH and OpenCode configuration alone. Rebuild after changing Swift or shader sources.

### Local text API

Set the same random key in the server and client environments. Start the server in the background so the client below can use the same shell.

```sh
export METALENGINE_KEY="$(openssl rand -hex 32)"
./metal serve --port 8080 &
server_pid=$!
```

Once the server prints its URL, send a streaming request. The final commands stop this example and clear the key.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $METALENGINE_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm3-omni:latest","messages":[{"role":"user","content":"Describe a solar eclipse."}],"stream":true,"max_tokens":128}'
kill -TERM "$server_pid"
unset METALENGINE_KEY
```

The server listens on IPv4 loopback, requires bearer authentication, rejects browser origins and exposes `/v1/models` and `/v1/chat/completions`. It streams or buffers one greedy text completion at a time. Send complete message history for follow-ups. The separate [batch executor](#concurrent-decoding) provides concurrent inference. Use the [media command](#mixed-requests-and-sampled-video) for image, video and audio inputs.

## Results on the M5 Air

The comparison uses the same local LFM3 Omni checkpoint and Ollama 0.40.19. Each row names its own workload. The measurements span several revisions. The CLI, streaming API and seven-case replay predate the normalization and grouped-attention changes below. Endurance results identify the layout tested. See the [sample records, commands and timing boundaries](evals/m5-air/README.md).

### Streaming text over localhost

**104.4 vs 75.6 delivered tokens/s** including prompt processing, first text and HTTP delivery. MetalEngine finished all eight paired requests sooner. Both servers used the same client, four prompts in both orders, matching token counts and 128 output tokens per request.

| Warm streaming API | MetalEngine | Ollama |
|---|---:|---:|
| Median time to first visible text | **48.0 ms** | 65.3 ms |
| Total time for 1,024 output tokens | **9.81 s** | 13.55 s |

This is **38.2% higher delivered throughput** with the native NVFP4 head versus Ollama defaults. All eight pairs differed in wording, and every reply hit its length cap. This measures speed at a fixed output budget. It cannot establish task completion or answer quality. [Driver and per-request data](evals/m5-air/README.md#same-client-over-http)

### Single-stream normalization

On the M5, the prepared decoder now combines residual and normalization work at both boundaries of each feed-forward block. [Matched runs against the previous native path](evals/m5-air/ffn/) raised throughput from **112.17 to 115.45 tok/s at 4K** and **92.46 to 95.30 tok/s near 32K**. The longer trials reduced p95 token gaps from 11.54 to 10.92 ms. These are cached 128-token replies, separate from the sustained run below.

### Prepared INT8 attention

The M5 now shares cache reads across four query heads from 257 through 8,191 visible positions. The 8,192+ path already did this. [Paired measurements](evals/m5-air/attention/) on three prompt suffixes showed **1.66% higher throughput at 4,096** and **3.89% at 7,936**, with 5.50% and 7.97% lower estimated GPU energy per token. The 128 generated IDs matched in all 48 pairs. These are comparisons with the previous native dispatch, excluding prefill.

### Sustained 32K decoding

The fastest sustained run used the opt-in four-row layout. We replayed the same cached prompt with the same binary from two starting states on AC. Each reply consumed the final prompt token and produced 128 predictions. All 998 replies reproduced the saved IDs.

| 15-minute replay | [Nominal start](evals/m5-air/unpack-nominal-endurance.json) | [Warm start](evals/m5-air/unpack-endurance.json) |
|---|---:|---:|
| Pooled stream | **85.93 tok/s** | **55.84 tok/s** |
| First → last minute | 97.86 → 73.78 | 60.94 → 54.03 |
| Final ten minutes | 81.02 tok/s | 55.11 tok/s |
| Final ten minutes, p95 token gap | 14.35 ms | 20.27 ms |
| Final ten minutes, estimated GPU energy | 65.05 mJ/token | 47.62 mJ/token |

The warm run used less GPU energy per token and delivered fewer tokens per second. These device-wide estimates include other GPU clients. The [power measurements](evals/m5-air/energy/fused.md#higher-power-replay-of-the-same-build) show why a short peak alone is a poor guide to sustained speed. The chart below covers the earlier default layout.

![15 minutes of 32K decode on a 24 GB M5 Air. The fused build averaged 71.23 tokens per second, the prior build 77.23 and earlier Ollama 54.18.](evals/m5-air/fused-endurance.svg)

| Cached 32K fiction task, 15 minutes | [Fused build](evals/m5-air/fused-endurance.json) | [Previous native](evals/m5-air/prepared-endurance.json) | [Earlier Ollama](evals/m5-air/ollama-endurance.json) |
|---|---:|---:|---:|
| Pooled decode | **71.23 tok/s** | 77.23 tok/s | 54.18 tok/s |
| Including resets and first tokens | 71.19 tok/s | 77.19 tok/s | 52.74 tok/s |
| First → last minute | 96.90 → 66.48 | 87.96 → 85.39 | 67.29 → 55.63 |
| Slowest minute | 65.16 tok/s | 65.00 tok/s | 43.26 tok/s |
| p95 between tokens | 17.07 ms | 17.07 ms | 22.39 ms |
| Completed 128-token replies | 501 | 543 | 371 |

**No minute reached 100 tok/s.** The fastest of the 501 timed replies delivered 127 token gaps in 1.28145 seconds (**99.11 tok/s**). GPU timestamps alone crossed 100 tok/s on 32 replies. Zero reached it at the stream callback. The fused run fell 31.4% from the first to last minute. Its slowest minute was 32.8% below the first, missing the 4% consistency goal. The process peaked at 1.76 GB. All 501 replies matched the saved token IDs on this one repeated question, including the known unsupported attribution.

The fused build averaged 31.5% more tok/s than the historical Ollama run and 7.8% fewer than the previous native run. These are separate sessions. Estimated device GPU power averaged 5.31 W during the fused run versus 7.09 W previously. Background activity, device state, prefix handling and transport can differ. The [matched short trials](evals/m5-air/ffn/) isolate the code change more closely. [Method and measurements](evals/m5-air/README.md#long-context)

The [four-row endurance check](evals/m5-air/energy/fused.md#integrated-15-minute-check) started with a warmer machine and averaged **55.51 tok/s** at 2.91 W estimated device GPU power. All 391 replies matched. The best minute of that run reached 69.23 tok/s. A [repeat from nominal thermal state](evals/m5-air/energy/fused.md#repeat-from-nominal-thermal-state) with the same binary averaged **72.97 tok/s**, starting at 96.35 and ending at 56.69. Keep the default for ordinary use until a sustained benefit is clear.

### Text generation

| Workload | MetalEngine | Reference | What it measures |
|---|---:|---:|---|
| Short prompt, warm CLI | **109.7 tok/s** NVFP4 head | 83.7 tok/s BF16 head | 10 replies per head, 128 tokens each, same prompt |
| Peak worker memory in those runs | 1,593 MB NVFP4 | **1,353 MB** BF16 | Highest physical footprint across two processes per head |
| 32K, controlled native comparison | **93.18 tok/s** prepared | 91.10 tok/s serial | 24 pairs, matched IDs in all 24, p95 gap 11.57 vs 11.97 ms |
| 32K, three long answers | **86.9–93.0 tok/s** | 65.5–67.6 tok/s Ollama | One fresh native replay per case against archived Ollama replies |
| Four simultaneous 128-token replies | **331.3 tok/s** aggregate | 256.4 tok/s Ollama | Native NVFP4 head, two warm bursts per engine |
| Same burst with the original head | **275.1 tok/s** aggregate | 263.5 tok/s Ollama | Native BF16 head, separate pair of runs |
| Four unequal replies | **207.7 tok/s** aggregate | 191.9 tok/s Ollama | BF16, 64 / 96 / 128 / 160 tokens |
| OpenCode tasks | **10.839 s**, 8/8 | 11.639 s, 8/8 Ollama | Four synthetic file tasks twice, including client startup |

The 32K decode rates exclude prompt processing. For the three 32,640-token prompts, building the initial prefix took **17.1–17.3 seconds**. With that prefix in memory, time to the first token of the follow-up was **126–181 ms**. Both engines passed **3/7** archived checks. They missed an identifier, a changed decision, an absent fact and an exact JSON format. The [document mode](#answer-questions-about-a-local-document) adds a separate source check. It was off for this comparison.

When a batch shrinks, the M5 now runs short, uncompressed attention for the remaining requests together. Across [20 paired trials per width](evals/m5-air/sweep/README.md#partial-batch-attention), two active streams went from **179.32 to 185.21 aggregate tok/s** and three from **230.40 to 239.79**. Every paired token sequence matched. Four active streams already used this path.

### Images, audio and memory

| Workload | MetalEngine | Ollama | Interpretation |
|---|---:|---:|---|
| Image, complete response | **1,700 ms** | 3,256 ms | Mean across three correct cases in both orders |
| Spoken question and image, complete response | **2,206 ms** | 3,868 ms | Mean across both invoice encodings in both orders |
| 1080p highlighted field, first response | **1,998 ms** | 3,779 ms | Both returned `VA-5187` |
| Spoken question over PNG invoice, first response | **2,238 ms** | 3,826 ms | Both returned $324.00 |
| Spoken question over JPEG invoice, first response | **2,068 ms** | 3,796 ms | Same invoice and question |
| Largest process peak over media pairs | **2,381 MB** | 4,677 MB | Each of 12 pairs used ≥47.2% less peak memory |
| Largest within-request p95 footprint | **2,376 MB** | 4,677 MB | Each pair used ≥48.4% less sampled memory |
| Four overlapping spoken-image requests | **1.281 s** | 2.275 s | Whole burst, one OCR miss on both |
| Short speech transcription with a negation | **251 ms** | 273 ms | Median completion, three runs, both preserved the negation |
| First playable speech, matched prompt and frame budget | **106 ms** | 132 ms | Median of 24 pairs, p95 165 vs 250 ms |
| Synthesis, matched prompt and frame budget | 3.20× real time | 3.09× real time | All 24 completed, small speed difference |

On the correct image cases the pooled first-response ratio was **1.96×**. The mixed cases reached **1.77×**. Metal times through first token ID and Ollama through first visible text over localhost. That favors Metal. Timing through full response delivery reduced the ratios to **1.92× and 1.75×**. These media runs used a BF16 output head, FP32 KV and a 4K context. Memory covers the native process or the Ollama runner and excludes the Ollama parent.

The broader speech test had different voice and length settings. Metal delivered the first playable chunk sooner in 82 of 95 completed pairs. One additional Metal request reached its frame limit, and the worst startup was slower at 379 vs 247 ms. On a separate evaluation the model still transcribed noise and music as speech. Image and chart questions also exposed errors. Neither OCR reliability nor hallucination prevention is solved.

### How close is this to the M5 limit?

The M5 path shares unpacked weight tiles between SIMD groups for large prompt projections, uses TensorOps for eligible vision projections, packs full-attention KV and overlaps CPU encoding with GPU execution during prepared decoding. The [earlier tuning notes](docs/TUNING-HISTORY.md) show how these paths evolved.

At 32K, a single logical pass over packed matrices, the NVFP4 head and the two caches accounts for about **1.19 GB per generated token**. A steady 100 tok/s would need about **119 GB/s** under that assumption. At 120 tok/s the figure is **143 GB/s** against [Apple's 153 GB/s specification](https://www.apple.com/macbook-air/specs/). Reuse, cache misses, extra reads and unrelated clients all change actual traffic. This estimate cannot establish hardware saturation.

During the paired 32K test, GPU command times accounted for 97.25% of prepared decode time. Eliminating every remaining gap at unchanged GPU time would take 93.18 to about 95.8 tok/s. Further gains need lower GPU time per token or more useful output per pass. Over the final ten minutes of the separate fused endurance run, GPU commands averaged **14.40 ms/token**. With the same time outside GPU commands, reaching 100 tok/s requires about **9.65 GPU ms/token** or a 33% reduction. At the same device GPU power, the budget is about 45 mJ/token compared with 66 measured.

### What comes next

1. **Correctness.** Check answers against the requested subject and version. Track incorrect OCR and invented transcripts alongside missed short or quiet speech. Keep these checks separate from raw model accuracy.
2. **Sustained efficiency.** Target 100 tok/s at 32K with less than 4% slowdown. Compare warm and cool starts, final-minute throughput, p95 token gaps and GPU energy per token. Sustained 120 tok/s remains a stretch goal.
3. **Concurrency.** Target 415.1 aggregate tok/s with four active requests at comparable latency. Measure unequal reply lengths separately and check every stream against independent decoding.

## Kernel self-check

```sh
swift run -c release metal-engine
```

This separate executable runs GPU and CPU checks before kernel timings. The [evaluation guides](evals/README.md) cover end-to-end outputs and quality checks.

## OpenCode on this Mac

After building `swift build -c release --product lfm3-check`, run the following
from the repository you want to work in. Replace the path with this checkout.

```sh
python3 -B /path/to/metal-engine/agent/serve.py
```

The launcher selects **LFM3 Omni · Metal** for one standalone OpenCode 2
session. It uses the installed Ollama checkpoint with a Swift Metal worker.
See [agent usage, limits and tests](agent/README.md).

## Layout

- `Sources/MetalEngine/`: device/pipeline cache, kernels, CPU references
- `Sources/MetalEngine/Shaders/`: MSL sources (runtime-compiled, not build-time)
- `Sources/metal-engine/`: CLI self-check + microbenchmark
- [Evaluation splits and one-use holdouts](evals/README.md) for new quality checks
- [Long-context evaluation](evals/long-context/README.md) with exact 32K fixtures, runners and recorded results

## Speech generation

Build with `swift build -c release`. The examples use the locally installed
`lfm3-omni:latest` checkpoint. The speech CLI accepts one English
passage and refuses to overwrite an existing file. The optional final
argument is the sampling seed.

```sh
.build/release/lfm3-check --speak "The library closes at six today." /path/to/new.wav 42
.build/release/lfm3-check --speak-gpu "The library closes at six today." /path/to/fast.wav 42
```

For streaming, reuse `SpeechPrompt` and `LFM3Speech` serially. Call
`readEnglish(_:using:female:maxFrames:rng:emit:)` to receive mono 24 kHz
Float PCM. To opt in from either CLI mode, append `--sentence-groups`
after the file path and optional seed. This groups complete sentences up to a
soft target of 32 whitespace-separated words to reduce runaway repetition
on longer passages. A single longer sentence stays intact. The original
input limits still apply (2,048 UTF-8 bytes and 512 tokens including the
template). All groups share one output budget and advance the same RNG.
For continuous synthesis (the CLI default), use `english(_:female:)`
and `generate(prompt:maxFrames:rng:emit:)` directly.

Both modes use the Metal backbone and CPU LiquidCodec. The default
`--speak` uses the reference Accelerate depth decoder. On an M5 running
macOS 26 or newer, `--speak-gpu` or `depthMode: .tensorOps` runs all
three MaskGIT passes on Metal. It uses 16-row tiles for the 12 slots and
encodes the first four predictions with the backbone. Sampling stays on
the CPU. It rounds matrix inputs to BF16, accumulates
in FP32 and can produce a different waveform with the same seed. After
the first frame, the CPU synthesizes the current waveform while Metal
processes the next backbone step. This mode requires the 12-codebook
Omni checkpoint and fails explicitly if the hardware is unsupported.
Each group starts fresh decoder and codec histories. It emits a first block
of 1,440 samples, blocks of 1,920 and a 480-sample tail. Play callbacks in
order until the call returns. Internal joins have a 5 ms fade on each side
with no added samples. Voice character, pauses and pronunciation can vary
between groups. Repetition is still possible. A frame limit error can follow
partial playback. The CLI writes a signed 16-bit WAV only on success.

## Optional local input checks

From the project root, with the existing prompt ID files in `ref/`:

```sh
.build/release/lfm3-check --audio-gen ref/quiet_speech.wav 32 --speech-check
.build/release/lfm3-check --read-digits /path/to/cropped-code.png
```

For the built-in transcription prompt, exact digital silence skips inference.
`--speech-check` additionally asks Apple's on-device SoundAnalysis classifier
for speech confidence in overlapping half-second windows. It skips inference
only when all windows score below 0.35 and cover the clip. It adds latency
and can reject faint or unusual speech. Clips under half a second or over a
minute, incomplete classifications, custom prompts and mixed inputs bypass
the added check. Omit the flag for ordinary transcription.

`--read-digits` uses Apple Vision alone for an isolated printed number.
It preserves leading zeros and returns `UNKNOWN` on disagreement, ambiguous
text, or missing text. An unreadable file is an error. This is a separate
OCR tool. It does not change model answers or validate a field in a document.

## Concurrent decoding

For greedy text, create `ContinuousBatch(model:)` on one serial executor.
Both output heads reuse each block across active requests. The default
BF16 head retains the tied weights. Passing `quantizedHead: true` to
`LFM3GPUModel` makes an additional NVFP4 approximation of those weights
at load time. Measure the two modes separately because answers can change.
Use `submit(id:prompt:limit:media:)` with token IDs and optional projected media. Call `step()` until `isEmpty`,
routing each event by ID and respecting `finished` even when the event has
no token. Submit or cancel between steps. Each step advances existing
sequences, frees completed slots and by default admits at most one waiting prompt.
For simultaneous arrivals on M5, pass `groupShortPrompts: true` to
`ContinuousBatch`. When idle it can admit a leading group of up to four
prompts of 2–64 tokens each. They share the feed-forward and vocabulary
projections, keeping separate attention state and convolution histories.
On M5, when all four requests have fewer than 255 prior tokens, eligible
attention layers share two dispatches across the four rows. The first
rotates queries and keys and writes each request’s own key and value cache.
The second computes attention. This requires 128-wide heads, FP32 cache
storage for the layer, and no window or cache wrap. Each row keeps its
own position. Longer or compressed layers retain per-request attention.
Two or three active rows use width-specific projections and a fused
feed-forward gate as longer batches drain. Grouped admission
can shorten the whole batch at the cost of a longer wait for the first
request. Single-token and longer prompts retain the original scheduling.
An arrival during decode can still pause other streams.
Do not call into a model or context concurrently. Failed GPU submissions
invalidate the active rows. Recreate those requests from the original inputs.

## Mixed requests and sampled video

Run `.build/release/lfm3-check --media-batch` with one JSON array per input
line. Add `--serial` for the single-slot control. Each array contains one
to four requests. For example, replace the paths with local files.

```json
[{"prompt":"Answer the spoken question about the image.","image":"scene.png","wave":"question.wav"},{"prompt":"How does the scene change?","video":"clip.mp4","frames":3,"limit":48}]
```

Use a nonempty prompt (up to 32,768 UTF-8 bytes), optional WAV (up to
20 seconds), and at most one image or movie per request. Output limits
default to 64 tokens and range from 1 to 1,024 within the context budget.
Movies contribute 2–4 ordered stills (default 2), sampled at equal interval
midpoints with longest side capped at 768 pixels. The movie soundtrack is
ignored. Pass a separate WAV for a spoken question. Events between samples
can be missed.

Preparation runs in input order before generation. Each media prompt is
prefilled separately, then active requests share decode. Projected spans
must be ordered, disjoint, within the prompt and match the model width.
The optional token suppression list applies to the entire executor.
The CLI returns one buffered JSON reply per line with texts, token IDs,
input lengths, sampled seconds and timing in milliseconds. First-token and
completion times are measured from the start of preparation through the
scheduler step that produced each event. They exclude output decoding and
delivery. `maxActive` counts unfinished rows after a step. `peakMB` is the
process high-water mark, including earlier requests on the same process.

The local check below needs the existing MLX reference environment. Pass a
new directory for its verification executable, test vectors and audio.

```sh
zsh evals/multimodal/run.zsh "$HOME/Dump/Scratch/metal-verify-$(date +%s)"
```

## Multimodal

The [Ollama 0.40.19 implementation](https://github.com/ollama/ollama/tree/v0.40.19/mlxrunner/model/lfm3)
is the architectural reference. Both the Swift and MLX checks apply the
embedding normalization once, immediately after patchification. The residual
after the final layer goes straight to the projector's own LayerNorm.
Regenerate any vision reference arrays saved before this correction.

- [x] Vision tower and projector, CPU and Metal. Streaming attention allows
      up to 8,192 prepared patches on supported hardware. The fallback
      retains its 4,096-patch limit.
- [x] Image preprocessing and media feature insertion
- [x] Audio encoder and projector
- [x] Speech depth decoder and waveform synthesis

## Answer questions about a local document

```sh
swift build -c release
echo '{"document":"The billing service uses settle_batch.","question":"Which method does the billing service use? Reply only with its name.","limit":64}' | .build/release/lfm3-check --documents
```

Pass one JSON object per line. The response contains `text`, the selected
`evidence` (source excerpts, which may be sensitive), and `attempts`.
The optional output limit defaults to 256 tokens per attempt and accepts 1–1024.
Documents are limited to 4 MiB and questions to 4096 UTF-8 bytes. Swift clients
can reuse `DocumentAnswerer` serially. Each generation starts a new session.

This opt-in path ranks paragraphs by query overlap weighted by rarity and reads
up to three excerpts. It uses one title-cased name inside the first question
sentence as a subject hint when unambiguous. Shared alphanumeric IDs can link
another passage. No evidence returns `UNKNOWN` without generation. The BF16 head
and INT8 full-attention cache generate a draft. If a recognized identifier lacks
an exact source match the engine retries once with the excerpts and a stricter
instruction, then returns `UNKNOWN` on a second failure. Drafts are buffered.

The checks cover code-like names, ticket IDs, simple standalone names and
backtick-marked words. Explicit single-identifier requests also accept a simple
code label or Markdown around the exact value. Other multi-word replies to these
requests are retried. When a lookup specifies one version and the excerpts
contain entries starting with “Release 4” or “Version 1.2”, only matching
entries and their continuation sentences supply evidence. A missing entry
returns `UNKNOWN` immediately. Inline comparisons, paraphrases and facts
split across excerpts can still be misinterpreted.
A symbol in a selected passage may still refer to the wrong entity. Prose,
numerical claims and general factual accuracy are not guaranteed. Use trusted
documents and review the returned evidence. See [document checks](evals/long-context/README.md#optional-document-qa).

The [eight fixed lookups](evals/regression/documents.json) now pass, including a case where the previous answer copied a removed function from an older release. All 22 [document checks](evals/long-context/README.md#optional-document-qa) also passed their scoring rules. These are regressions for the opt-in document path. The model still makes unsupported claims in ordinary generation.

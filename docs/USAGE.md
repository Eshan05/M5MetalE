# Using MetalEngine

Start with the [download or source build instructions](../README.md#quick-start). Run CLI examples from the extracted `MetalEngine` folder or the repository root. Swift examples, test fixtures and benchmark scripts require the source checkout.

[Text commands](#text-commands) · [Embeddings](#embeddings) · [Local API](#local-text-api) · [OpenCode](#opencode-on-this-mac) · [Documents](#answer-questions-about-a-local-document) · [Media](#mixed-requests-and-sampled-video) · [Live transcription](#live-transcription) · [Speech](#speech-generation) · [Input checks](#optional-local-input-checks) · [Batching](#concurrent-decoding)

## Compatibility

| Component | Requirements |
|---|---|
| Mac | Apple Silicon (arm64). The full workflow was verified on an M5 MacBook Air with a 10-core GPU and macOS 26.6. Earlier chips and macOS versions have not been validated for all features. |
| GPU features | The M5 TensorOps paths, including `--speak-gpu`, require Apple GPU family 10 and macOS 26 or later. |
| Prebuilt CLI | Python 3.10+ available as `python3`. The launcher uses the standard library. The archive includes the Swift worker and Metal shaders. Keep the hidden `.build` directory and `agent` folder alongside `metal`. |
| Source build | Apple’s Command Line Tools with Swift Package Manager (tested with Swift 6.3). Full Xcode is optional. |

The release binary is ad hoc signed, without a Developer ID signature or Apple notarization. The SHA-256 check verifies the archive against the downloaded checksum. It does not verify the publisher’s identity.

## Text commands

The checkpoint must already be in the local Ollama store. If you need it, `ollama pull lfm3-omni:latest` is a separate download. The loader honors `OLLAMA_MODELS` and otherwise reads `~/.ollama/models`. The [benchmark manifest](../evals/long-context/manifest.json) pins the tested checkpoint by digest. A later `latest` tag may differ.

- **Run** accepts a quoted prompt or piped text. Replies stream to stdout. Statistics go to stderr. Use `--no-stats` for a quiet pipeline.
- **Chat** keeps weights and conversation in memory. `/reset` clears the conversation and `/exit` quits. Exact prefix matches can reuse cached tokens. The context budget is 32,768 tokens including the template, history and reply. The engine limits generation to the remaining space. It never silently drops earlier turns.
- **Bench** prints JSON for one excluded warm-up followed by fresh prompt passes with resident weights. Use `--prompt` to change the input. Rates count intervals between streamed tokens, excluding prefill, first token and stop. Short replies can have no measurable interval. The terminal title shows running throughput and worker peak every 32 tokens during interactive generation on compatible terminals.
- **Precision** defaults to the NVFP4 vocabulary projection and INT8 full-attention cache with FP32 sliding attention in all four commands. Add `--head bf16` to retain the checkpoint's original output projection. The NVFP4 body stays the same. Rounding can change answers. The extra quantized projection occupies memory alongside the tied embedding.

`./metal` runs from its own folder. It leaves Apple's `metal` compiler, your PATH and OpenCode configuration alone. If you build from source, rebuild after changing Swift or shader sources.

### Reuse the packed output head

By default the engine packs the NVFP4 output weights directly into shared Metal buffers at startup. It writes no head cache to disk.

Use `METALENGINE_HEAD_CACHE=1 ./metal chat` to save the NVFP4 vocabulary projection between launches. The same setting works with `run` and `serve`. The first launch packs and writes the head, which costs extra time. Later launches validate and map it. Generation still uses the same weights and precision.

- Caching is off by default. Unset the variable or set it to `0` to skip both reads and writes. BF16 output bypasses this cache.
- The default location is `~/Library/Caches/MetalEngine/heads`. An absolute directory path instead of `1` selects a private cache location. Allow about 147 MB per LFM3 Omni checkpoint. Entries contain derived model weights only. Handle them like the original checkpoint.
- Removing an entry is safe. A missing or invalid entry is rebuilt. An unavailable directory leaves the ordinary in-memory path working.

After a release build, `python3 -B evals/m5-air/head_cache.py` compares fresh workers with caching off and on, then checks recovery from damaged entries in a temporary directory.

### Experimental M5 options

- **Four-row projections** are available with `./metal chat --four-rows` on M5. [Paired 32K trials](../evals/m5-air/energy/fused.md) measured 5.3% higher pooled throughput and 5.1% less device GPU energy per token. The effect on p95 varied. A subsequent [unpacking change](../evals/m5-air/energy/fused.md#packed-weight-unpacking) gained 6.0% in separate short paired tests against the previous four-row implementation. At 32K the [same updated build](../evals/m5-air/energy/fused.md#higher-power-replay-of-the-same-build) averaged **85.93 tok/s** over 15 minutes from a nominal thermal start and **55.84 tok/s** from a warm start. Its fastest full reply reached 98.61 tok/s. Keep the default for ordinary use.
- **GPU energy** is an opt-in experiment on M5. Try `./metal chat --paired-rows`. [Two 32K comparisons](../evals/m5-air/energy/) measured 6–8% lower device GPU energy per generated token. Speed varied and one prompt had slower p95 token delivery.

## Embeddings

Use the [prebuilt CLI or a source build](../README.md#quick-start) on an Apple GPU family 10 Mac running macOS 26 or later.
EmbeddingGemma 2 reads the local `embeddinggemma-2:440m` NVFP4 checkpoint directly.
It can run independently of LFM3 Omni and the Ollama server.

```sh
# Only if this checkpoint is missing from your Ollama store
ollama pull embeddinggemma-2:440m

./metal embed "How does the request queue work?"
./metal embed < agent/batching.py
./metal embed --image screenshot.png "Find the failed request"
```

Each result contains a unit-length vector at `data[0].embedding` and a token count
at `usage.prompt_tokens`. The default `raw` mode passes inputs through unchanged.
Keep it for existing raw indexes, manually prefixed text and all image inputs.

For a new retrieval index, embed the stored text or source code with `document`.
Use `query` to search prose or `code-query` to find code by description.

```sh
./metal embed --mode document --title "Server guide" "Run ./metal serve to start the local server."
./metal embed --mode query "How do I start the server?"
./metal embed --mode document < agent/batching.py
./metal embed --mode code-query "Group requests while preserving input order"
```

| CLI `--mode` or HTTP `mode` | Text sent to the encoder |
|---|---|
| `raw` | Supplied input |
| `query` | `task: search result \| query: {text}` |
| `code-query` | `task: code retrieval \| query: {text}` |
| `document` | `title: {title} \| text: {text}` |

Omitting the title uses the literal `none`. These modes add the prompt every
time. Supply unprefixed text and count the prompt toward the byte and token
limits. If you change how stored documents are formatted, re-embed the corpus
in a separate index before switching over.

For repeated queries, start one authenticated loopback server. Use
`--embeddings-only` to avoid loading the chat model or `--embeddings` to run
both endpoints. The default chat server leaves embeddings disabled.

For repeated single searches, reuse one HTTP/1.1 client. A successful
`POST /v1/embeddings` can keep its loopback connection open for the next
request. Send the bearer key every time. Each request computes a fresh
vector. Clients that send `Connection: close` still work.

```sh
export METALENGINE_KEY="$(openssl rand -hex 32)"
./metal serve --embeddings-only --port 8080 &
server_pid=$!
# After the server prints its URL, in the same shell
curl -sS http://127.0.0.1:8080/v1/embeddings \
  -H "Authorization: Bearer $METALENGINE_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"embeddinggemma-2:440m","input":["queue depth","worker backlog"]}'
kill -TERM "$server_pid"
```

- Set `mode` once per HTTP request. In `document` mode, each input object can
  include its own nonempty `title`. For example, send
  `{"model":"embeddinggemma-2:440m","mode":"document","input":[{"title":"Queue","text":"Group waiting jobs."},"Untitled text"]}`.
  Search that index with a separate request such as
  `{"model":"embeddinggemma-2:440m","mode":"query","input":"How are jobs grouped?"}`.
- `input` accepts a string, an object with `text` and/or `image`, or an ordered
  list of 1–32 such inputs. Each object yields one joint vector. Supply a single
  PNG or JPEG as raw base64 in `image`. URLs and file paths are rejected.
- Each item allows 128 KiB of UTF-8 text and 8,192 tokens including special
  tokens and image features. Larger inputs return an error without truncation.
  Each image is limited to 8 MiB, 24 megapixels, 16,384 pixels per side and
  a 280:1 aspect ratio. The full JSON body must fit in 12 MiB.
- `dimensions` is fixed at 768. `encoding_format` defaults to `float`.
  Use `base64` for little-endian float32 bytes.
- One worker handles up to four simultaneous requests. Short texts can share
  a GPU pass with independent positions, attention boundaries and pooling.
  When the worker is busy or another connection is waiting, the server allows
  up to 0.5 ms to collect nearby single-text requests of at most 512 UTF-8 bytes.
  A lone request skips this wait. Extra requests receive HTTP 429 while all
  four upload slots are occupied. Vision weights load on the first image.
  The server unloads the model after ten idle minutes.
- Short text groups (up to four items, each at most 512 UTF-8 bytes) can run
  between GPU operations while a longer document or image request is in progress.
  One worker owns the weights. Indexing continues between groups, using separate
  activations and the entire document context. Three upload slots remain when
  one indexer is active. Image preprocessing and initial model loads can still
  delay a query.
- Single text passes up to 64 tokens reuse a bounded workspace (about 6 MiB,
  capped at 16 MiB) and up to four dispatch plans keyed by token count. The
  engine recomputes the vector from the current input on every request.
- In Swift, reuse a single `try EmbeddingGemma()` instance per serial owner.
  Call `try encoder.embed(text, image: data)` with optional image bytes to get
  `vector` and `tokens`.

## Local text API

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

The server listens on IPv4 loopback. Every endpoint requires the launch key.
Requests with a browser origin are rejected. Send complete history for follow-ups.
`GET /v1/models` lists the model and `POST /v1/chat/completions` accepts the
[greedy text and tool subset](../agent/README.md#scope), with optional SSE.
The default continuous server also accepts [multimodal chat](#multimodal-chat).

### Continuous HTTP batching

`./metal serve` admits up to four independent requests and queues up to 16
more. Each has private KV and convolution state. The default reports zero
cached prompt tokens. The language model advances active replies together,
then takes one turn preparing a queued prompt. Each slice holds up to 512
tokens. While a reply is streaming, slices over 256 tokens run in three
groups of eight layers. Each request keeps its intermediate state between
turns. Closing the client connection
cancels its work at a scheduling boundary. Slow readers have bounded output
queues. When one fills, the server ends that stream. Treat a missing
`[DONE]` as an interrupted response.

`GET /v1/status` reports queue depth, capacity, media preparation, prompt
processing, decoding, completed requests and cancellations. It contains no
prompt or client identifiers. A full queue or a busy native worker returns
HTTP 429. [Measurements and checks](../evals/m5-air/http/).

### Multimodal chat

Use `POST /v1/chat/completions` with the complete `messages` array on each
turn. Include earlier attachments and assistant responses, even when your
next question is just text. The server follows the supplied order. You can
edit an earlier turn or branch a conversation by changing that array.
The session ID only controls feature reuse. It never retrieves messages.

User content can be a string or a list of these blocks. Assistant, system,
developer and tool messages retain their usual text and tool formats.

| Block | Payload |
|---|---|
| `text` | `{"type":"text","text":"What changed?"}` |
| `image_url` | `{"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}` or JPEG (`image/jpeg`). Omit `detail` or use `auto`. |
| `input_audio` | `{"type":"input_audio","input_audio":{"format":"wav","data":"…"}}` with raw base64 WAV, up to 20 seconds per recording. |
| `video_url` (MetalEngine extension) | `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,…","soundtrack":true}}` or MOV (`video/quicktime`). Native timestamped video includes its soundtrack by default. Set `soundtrack` to false to mute it. |

All media is inline. Chat reads images and WAVs in memory and decodes videos
from private temporary files removed after the request. URLs and paths to
external resources are rejected. Up to 64 attachments can share the 32 MiB
JSON body limit, including base64. The entire conversation must fit in the
32,768-token context. Oversized histories fail instead of dropping turns.
The serial server accepts text chat. The per-session OpenCode launcher also
accepts PNG and JPEG attachments. For WAV or video, use continuous HTTP chat
or launch OpenCode with `--generate-content`.

#### Cache repeated visuals

Launch `./metal serve --media-cache-mib 32` with the [server key](#local-text-api)
set. A positive worker budget (maximum 64 MiB, default zero) and an explicit
`cache_session` (1–128 UTF-8 bytes) are both required. Choose a unique ID for
each conversation. The same rules apply to `/v1/media`. Session IDs separate
entries within a trusted worker. Use separate servers and keys for different
trust boundaries.

From the repository root, send an image and then ask a text follow-up.

```python
import base64, json, os, uuid
from pathlib import Path
from urllib.request import Request, urlopen

png = Path("evals/m5-air/repro/fixtures/shapes-512.png").read_bytes()
image = "data:image/png;base64," + base64.b64encode(png).decode()
history = []
session = uuid.uuid4().hex

def ask(content):
    history.append({"role": "user", "content": content})
    body = dict(model="lfm3-omni:latest", messages=history, cache_session=session, max_tokens=64)
    request = Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["METALENGINE_KEY"]})
    with urlopen(request) as response:
        result = json.load(response)
    history.append(result["choices"][0]["message"])
    print(history[-1]["content"], result["usage"]["prompt_tokens_details"])

ask([{"type": "image_url", "image_url": {"url": image}},
     {"type": "text", "text": "Describe the shapes."}])
ask("What color is the square?")
```

Only projected visual features are cached in RAM. The worker shares one
least-recently-used budget across sessions, with a 64-entry cap. Entries too
large for the budget bypass the cache. Restarting the server clears it.
Encoders stay warm between turns, including intervening text turns. A macOS
memory warning or critical pressure event drops the worker’s retained encoder
and visual cache. In-flight encoding keeps its own reference until it finishes.
The next media request may take longer while the encoder reloads. The same
policy applies to the local media batch worker. There is no idle timeout.
[Image bytes and video frame pairs](../evals/m5-air/features/#what-is-safe-to-reuse)
determine matches. Each request recomputes audio, soundtrack alignment,
prompt processing and generation. Repeated uploads still count toward the body
limit. Media requests with caching enabled report `visual_cache_hits` and
`visual_cache_misses` in `usage.prompt_tokens_details`. Counts refer to images
or frame pairs. `cached_tokens` counts only reused decoder tokens. For SSE use
`"stream_options":{"include_usage":true}`.

### Native HTTP requests

Use the same bearer key while the default server is running. These are local
JSON extensions. Every POST includes `"model":"lfm3-omni:latest"`. Encode files
as plain base64 strings. Paths, URLs and data URL prefixes are unsupported.
The server creates temporary files in a private directory and removes them
after each request. Four simultaneous native requests can hold upload slots.

| Route | Request fields | Response |
|---|---|---|
| `POST /v1/media` | `prompt`, at least one of `image` (PNG/JPEG), `video` (MP4/MOV) or `wave` (WAV). One visual input. Optional `cache_session`, `max_tokens` (1–1024), `stream`, `stream_options`, `frames`, `soundtrack`. | Chat completion or SSE |
| `POST /v1/audio/transcriptions` | `wave`, up to 20 seconds. Exact digital silence returns `NO SPEECH`. | JSON with `text` |
| `POST /v1/audio/speech` | English `input`, optional `voice` (`female` or `male`), unsigned `seed`, `sentence_groups`, `response_format` (`wav`). | Complete 24 kHz mono WAV |
| `POST /v1/documents` | `document`, `question`, optional `max_tokens` (1–1024) | Checked `text`, `evidence`, `attempts` |
| `POST /v1/read-digits` | `image` of a single cropped code | JSON with `text`, preserving leading zeros, or `UNKNOWN` |

Media and transcription share the continuous decoder with chat. They use
the server's selected head and INT8 full-attention cache. Video includes its
soundtrack by default. A separate WAV is a spoken question. Set
`"soundtrack":false` to mute the movie, or `"frames":2` through 4 to sample
stills without movie sound. Speech synthesis, document verification and digit
recognition use one independent on-demand process slot. Speech uses the M5
TensorOps path. These tasks can still compete for GPU time and memory.
Live drafts and microphone capture remain local to `./metal listen`.

JSON body limits including base64 are 32 MiB for media, 12 MiB for transcription
or digits, 8 MiB for documents, 16 KiB for synthesis and 1 MiB for text chat.
Chat with attachments accepts up to 32 MiB including up to 1 MiB of rendered
text and tool instructions. Images are limited to 32 million pixels each.

```sh
# With the server running and METALENGINE_KEY exported in this shell
curl -fsS http://127.0.0.1:8080/v1/status -H "Authorization: Bearer $METALENGINE_KEY"
python3 - <<'PYTHON' | curl -fsS http://127.0.0.1:8080/v1/media \
  -H "Authorization: Bearer $METALENGINE_KEY" -H 'Content-Type: application/json' --data-binary @-
import base64, json, pathlib
image = pathlib.Path("evals/m5-air/repro/fixtures/shapes-512.png").read_bytes()
print(json.dumps(dict(model="lfm3-omni:latest", image=base64.b64encode(image).decode(),
                      prompt="What color is the square?")))
PYTHON
```

### Conversation reuse

Choose `./metal serve --serial` for one text completion at a time with
prefix reuse. Only the models and chat routes are available in this mode.
The per-session OpenCode launcher keeps its original serial worker.

Each worker is a single trust boundary. Use separate workers and keys for unrelated users. Keep sending the complete chat history. The worker tokenizes it and selects the longest **exact** saved prefix with at least one new token. The API reports the number reused in `usage.prompt_tokens_details.cached_tokens`. Editing an earlier token rules out any continuation that depends on it.

- The active chat continues directly. When you switch chats, the worker saves the consumed token IDs, sliding windows and convolution history. It keeps untouched full-attention keys and values in the same GPU buffers, copying only 128-token blocks that a restore, prompt or maximum-length reply could overwrite.
- Shared system instructions and tool definitions can reuse the last complete 512-token block boundary in the initial system message. The checkpoint stays immutable while each branch advances. Shorter instructions are processed normally to preserve prefill chunking.
- On fresh text prompts of at least 4,096 tokens, the worker also saves the last 512-token boundary strictly before the end. A retry or a new question about the same document can resume there if all preceding tokens match. This shares the existing budget. Use `./metal serve --serial --no-tail-checkpoint` or `python3 -B agent/serve.py --no-tail-checkpoint` to keep only the earlier reuse behavior. The linear `./metal chat` command keeps only its active conversation.
- The default **64 MiB** budget covers inactive token IDs and copied state. The worker keeps up to 16 prefixes, favoring recent entries that fit. Model weights, the active session and temporary work buffers use additional memory. macOS memory pressure clears inactive entries.
- A short interruption can leave most of a 32K chat intact. Two unrelated long chats can require more space. When a prefix no longer fits, the worker drops it and processes the supplied history again on return. Use `./metal serve --serial --prefix-cache-mib 256` to allow larger overlaps.
- Set `--prefix-cache-mib 0` to keep only the active conversation. Restarting the worker clears all history. The engine writes no prefix data to disk. A cancelled turn cannot become a saved continuation. Completed prompt checkpoints may remain reusable.

[Replay and isolation checks](../agent/README.md#local-checks) cover interleaved requests and the system and tool paths. Reuse reduces time spent processing repeated input. Fresh prompts and token generation still run through the same kernels.

## Codex and T3 Code

Run `./metal codex` with the installed Codex CLI. For microphone messages in T3 Code, configure the [shared local service](../agent/README.md#shared-local-service-on-macos) and select the dedicated Codex provider with raw audio enabled. The service also accepts OpenCode requests.

## OpenCode on this Mac

After building `swift build -c release --product lfm3-check`, run the following
from the repository you want to work in. Replace the path with this checkout.

```sh
python3 -B /path/to/metal-engine/agent/serve.py
```

The launcher selects **LFM3 Omni · Metal** for one standalone OpenCode 2
session. It uses the installed Ollama checkpoint with a Swift Metal worker.
Attach a PNG or JPEG with `-- run -f screenshot.png -- "Explain this screen."`
after the launcher path. Use `--text-only` before the first `--` to disable images.
For WAV and video, use the local GenerateContent adapter. The launch uses
a loopback endpoint and an ephemeral key. Inference stays on the Mac.

```sh
python3 -B agent/serve.py --generate-content -- run -f question.wav -f clip.mp4 -- "Answer the spoken question."
```

See [agent usage, limits and tests](../agent/README.md#attach-audio-and-video).

## Answer questions about a local document

```sh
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
documents and review the returned evidence. See [document checks](../evals/long-context/README.md#optional-document-qa).

The [eight fixed lookups](../evals/regression/documents.json) now pass, including a case where the previous answer copied a removed function from an older release. All 22 [document checks](../evals/long-context/README.md#optional-document-qa) also passed their scoring rules. These are regressions for the opt-in document path. The model still makes unsupported claims in ordinary generation.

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

### Repeat media

For HTTP clients, [enable visual caching in multimodal chat](#cache-repeated-visuals)
or send `cache_session` to `/v1/media`. The examples below use the line-based worker.

Run one resident worker and send one JSON array per line. Choose a distinct
`cacheSession` for each conversation. Send a standalone clear command to
forget that session's visual features.

```sh
.build/release/lfm3-check --media-batch --media-cache-mib=16 <<'EOF'
[{"cacheSession":"demo","image":"scene.png","prompt":"What is in the foreground?"}]
[{"cacheSession":"demo","image":"scene.png","prompt":"What is in the background?"}]
{"clearMediaCache":"demo"}
EOF
```

The default budget is zero. A positive budget (up to 64 MiB) and a session
ID (1–128 UTF-8 bytes) are both required for reuse. A worker keeps up to 64
entries in RAM and evicts the least recently used first. The budget covers
projected FP32 rows across all sessions. Enabled replies include `visualCache`
with per-batch counts and current occupancy. IDs are namespaces inside a
trusted worker. They provide no authentication.

Only matching images or decoded frame features are reused. The worker reads
timestamps, audio and questions afresh and starts each answer with fresh
decoder state. [Replay and memory measurements](../evals/m5-air/features/).

### Video with sound

Omit `frames` to use native LFM3-Omni video. The first audio track plays
the role of the soundtrack. A separate `wave` follows the movie as a spoken
question in its own user turn when the movie has a soundtrack. Set
`soundtrack` to `false` to mute only the movie.

For a typed question, the engine can add an approximate time range for
an isolated sound after at least one second of quiet. The estimate uses
quarter-second audio levels and also responds to music and noise. It
preserves the full audio and skips the hint if context space is tight.

```json
[{"video":"clip.mp4","prompt":"What happens just after the bell rings?"}]
[{"video":"clip.mp4","wave":"question.wav","prompt":"Answer the spoken question about the video."}]
[{"video":"clip.mp4","soundtrack":false,"wave":"question.wav","prompt":"Answer using only the visible action."}]
```

- **Native video** samples about two frames per second, distributed from
  first to last in presentation order. It selects 4–384 frames or all
  available frames for shorter inputs. Adjacent samples share a temporal
  patch and a midpoint timestamp. An odd final frame pairs with itself.
  Resolution adapts to the remaining context, the vision tower's patch
  limit and the checkpoint budget of 12,288 visual tokens per video.
  Brief events between samples can be missed.
- **Soundtrack** uses the movie clock. The encoder processes mono 16 kHz
  audio once and splits the embeddings at the first frame of each new
  pair. An absent track produces a visual-only movie. The current audio
  downsampler processes the entire track in memory, so a soundtrack ending
  after 192 seconds returns an error. Trim the clip or mute its soundtrack.
- **Lightweight mode** uses explicit `frames` from 2 through 4. It takes
  ordered still images at equal interval midpoints with the longest side
  capped at 768 pixels. It ignores the soundtrack, accepts a separate WAV
  and rejects `soundtrack: true`. A soundtrack option requires a video.
- **Inspection** uses `sampleTimes` for the actual sampled seconds. When any
  request uses native video, `videoInfo` has one entry per request with
  null for other modes. It reports resized width and height, pair midpoint
  timestamps, soundtrack token counts per pair and independent question
  tokens. `hardwareDecoded` is true only for verified hardware decoding
  through VideoToolbox. Other codecs can fall back to AVFoundation.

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

## Live transcription

Run `./metal listen --mic`, wait for **Listening**, then speak. Press Return to finish or Ctrl-C to cancel. Capture stops automatically at 20 seconds. The first time, [macOS asks for microphone permission](https://developer.apple.com/documentation/avfoundation/requesting-authorization-to-capture-and-save-media). You can review it in System Settings → Privacy & Security → Microphone. Audio stays in memory.

```sh
./metal listen --mic
./metal listen --mic --final-only
./metal listen < utterance.s16le
```

The pipe reads **raw 16 kHz mono signed 16-bit little-endian PCM** and finishes at EOF. It rejects empty, incomplete and over-20-second input. A recorder can write arbitrary packet sizes. To try a fixture without granting microphone access, strip its WAV container using Python.

```sh
python3 -c 'import sys,wave; w=wave.open("evals/m5-air/repro/fixtures/fox396.wav"); sys.stdout.buffer.write(w.readframes(w.getnframes()))' | ./metal listen
```

- After the first 1.28 seconds of audio, the stream checks for changed text every 160 ms of audio, widening to 320 ms around ten seconds. Decoding time and pauses affect when text appears on stderr. A draft replaces the previous hypothesis and can change. Short clips may finish before any draft appears. A terminal shows the latest line, and redirected stderr records each update.
- Stdout receives the final transcript once. The decoder uses the same BF16 vocabulary head, FP32 cache, prompt and suppression rules as the single-item media command. Each pass has a 128-token output limit. On M5 the decoder reuses unchanged audio within this utterance and checks proposed tokens from the previous draft against the current audio. Stopping capture can interrupt a draft. The final pass still consumes the complete recording.
- `--final-only` skips provisional decoding. Both modes process incoming audio incrementally. Exact digital silence returns `NO SPEECH`. Noise or music can still trigger invented words. For a complete WAV already on disk, use the [media command](#mixed-requests-and-sampled-video).

### Swift stream

Create one [LFM3TranscriptionStream](../Sources/MetalEngine/Models/LFM3/Audio/TranscriptionStream.swift) per utterance. Send normalized mono Float PCM at one fixed rate from 8 to 192 kHz. Call serially on a worker outside the audio callback. Discard the stream after an error or `finish()`.

```swift
import MetalEngine

func transcribe(_ packets: [[Float]], rate: Int, onDraft: (String) -> Void) throws -> String {
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let stream = try LFM3TranscriptionStream(store: store, sampleRate: rate)
    for packet in packets {
        if let draft = try stream.push(packet) { onDraft(draft) }
    }
    return try stream.finish()
}
```

The encoder preserves overlapping STFT samples, convolution history, sliding attention and absolute positions. Before 64 encoder tokens, previews use disposable CPU state. At 64 tokens the encoder can use the same TensorOps path as a complete clip. If a Metal operation fails, the encoder rebuilds its history from the retained downsampled rows on CPU. The [encoder measurements](https://github.com/Eshan05/M5MetalE/blob/eb0c53edf0f61e1a2d8d8483ee9f6098ce8ba600/evals/m5-air/second-pass/README.md#streaming-audio-encoding) exclude draft decoding.

## Speech generation

The examples use the locally installed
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

From the project root, with the existing prompt ID files in `evals/reference/`:

```sh
.build/release/lfm3-check --audio-gen evals/reference/quiet_speech.wav 32 --speech-check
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

## Multimodal verification

The [Ollama 0.40.19 implementation](https://github.com/ollama/ollama/tree/v0.40.19/mlxrunner/model/lfm3)
is the architectural reference. Both the Swift and MLX checks apply the
embedding normalization once, immediately after patchification. The residual
after the final layer goes straight to the projector's own LayerNorm.
Regenerate any vision reference arrays saved before this correction.

The local check below needs the existing MLX reference environment. Pass a
new directory for its verification executable, test vectors and audio.

```sh
zsh evals/multimodal/run.zsh "$HOME/Dump/Scratch/metal-verify-$(date +%s)"
```

## Kernel self-check

```sh
swift run -c release metal-engine
```

This separate executable runs GPU and CPU checks before kernel timings. The [evaluation guides](../evals/README.md) cover end-to-end outputs and quality checks.

## Source layout

The [runtime](../Sources/Runtime/) builds as `lfm3-check`, the Swift worker behind `./metal`. The [kernel benchmarks](../Sources/Benchmarks/) build as `metal-engine`. Both use the same [MetalEngine library](../Sources/MetalEngine/).

| Library directory | Responsibility |
|---|---|
| [Models/LFM3](../Sources/MetalEngine/Models/LFM3/) | LFM3 text, vision, audio input and speech generation |
| [Core/Metal](../Sources/MetalEngine/Core/Metal/) | Device, pipelines, buffers and command submission |
| [Kernels](../Sources/MetalEngine/Kernels/) and [Shaders](../Sources/MetalEngine/Shaders/) | Swift compute helpers and the Metal sources compiled at runtime |
| [Weights](../Sources/MetalEngine/Weights/) and [Tokenizers](../Sources/MetalEngine/Tokenizers/) | Ollama storage, safetensors mapping and the Omni tokenizer |
| [Inference](../Sources/MetalEngine/Inference/) | Document answers, digit recognition and speech screening |
| [Scheduling](../Sources/MetalEngine/Scheduling/) | Continuous batching of LFM3 generation sessions |

The scheduler owns per-request decoder state. A model that returns embeddings can use the Metal context and compatible kernels directly without allocating a generation session.

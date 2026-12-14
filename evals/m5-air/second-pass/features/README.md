# Session-scoped visual feature caching

Repeated media reached the first generated ID **18–45% sooner** on the 24 GB M5 Air. All 96 paired repeats across two runs were faster. Enable it with [a byte budget and a session ID](../../../../docs/USAGE.md#repeat-media). The original measurements below compare independent builds. The [replay](replay.sh) now runs the same release executable in two processes with caching off and on.

## Results

Median milliseconds from the start of batch preparation to the first generated ID. Each row has six measured rounds per arm after warmup. Cold means the model was warm and the session's feature cache was empty. Repeat savings compare the two medians against the original worker.

| Input | Original | Cold | Repeat | Saved |
|---|---:|---:|---:|---:|
| Shapes, 512 px | 151.5 | 151.3 | 109.6 | 27.6% |
| Invoice PNG | 1,103.7 | 1,097.6 | 607.5 | 45.0% |
| Video with sound, 8 samples | 298.1 | 299.1 | 244.5 | 18.0% |
| Video with sound, 7 samples | 268.7 | 270.1 | 215.4 | 19.9% |
| Digit OCR, 768 px | 352.6 | 351.2 | 256.9 | 27.2% |
| Highlighted row, 1080p | 1,120.0 | 1,110.2 | 618.9 | 44.7% |
| Spoken question + invoice PNG | 1,186.0 | 1,175.1 | 720.5 | 39.3% |
| Spoken question + invoice JPEG | 1,187.5 | 1,183.7 | 721.5 | 39.2% |

- Cold medians ranged from 0.92% faster to 0.51% slower. These small differences do not establish an advantage for unique inputs.
- All generated token IDs, decoded answers, input lengths, sample times and video metadata matched within each case. Seven of eight answers matched the expected facts. All arms read the [digit image](../../repro/fixtures/code768.png) as `4567` instead of `7352`. The timing includes that failure.
- Original and candidate worker lifetime peaks reached 2,007.2 and 2,051.8 MB respectively. The largest median per-request p95 footprint increase was about 42 MB. A 16 MiB feature limit bounds retained FP32 payload. It excludes allocator overhead, scratch, media currently in use and model storage. These process-level differences include runtime and allocator variation.
- Timings are internal first-ID measurements. The JSON reply arrives after generation. For the invoice, external median request time fell from 1,128 to 631 ms. This experiment measures media preparation and generation on a local worker. It does not measure HTTP latency, sustained decode or power.

[Raw timings](features.csv) · [State transitions](checks.csv) · [Scorer](score.py)

### Clean replay

A second run rebuilt both binaries and the movies in a new directory. All [48 repeat comparisons](confirmation/features.csv) improved again. Median first-ID savings ranged from 18.2% to 45.1%. The invoice went from 1,107 to 608 ms, and the spoken PNG case went from 1,189 to 723 ms. The lifetime peak difference was 53.3 MB (2,009.5 to 2,062.8 MB). The same OCR error persisted. All [36 state transitions](confirmation/checks.csv) passed, including seven pairs with different movie PCM. The first run remains the CI reference.

### Release worker

With the same release binary in both processes, [48 of 48 repeats](integrated/features.csv) improved. Median time to first ID fell by 19.5–44.9%. All [36 state checks](integrated/checks.csv) passed. Seven comparisons had different decoded PCM. The digit image still failed on both paths.

## What is safe to reuse?

The [MLX-VLM feature cache](https://github.com/Blaizzy/mlx-vlm/pull/913) demonstrates reuse of projected vision outputs across turns. [vLLM's media documentation](https://docs.vllm.ai/en/latest/features/multimodal_inputs/#cached-inputs) describes including the input and processor settings in cache identity and warns about caller-supplied media identifiers. The [original MetalE probe](../../experiments/README.md#3-reuse-visual-features) used one private stream and cleared the whole cache on overflow.

[VisualCache.swift](../../../../Sources/Runtime/VisualCache.swift) and [the media worker](../../../../Sources/Runtime/MediaBatch.swift) retain only the raw FP32 projected vision rows and token count. The model and preprocessing configuration are fixed for the worker lifetime. Changing either requires a new worker.

- A still image uses SHA-256 of the same file bytes passed to the decoder. A different pathname can hit. A same-size replacement at the same path with the same modification time misses.
- Native video uses the ordered pair of resized RGB frames and grid dimensions. The final odd frame is repeated as in the normal encoder. Explicit sampled stills use a separate key space. Movie reading, frame selection and resizing still run on every request.
- The worker rebuilds timestamps, sound, external WAV questions, prompts, span positions and generation state on every request. An anonymous request bypasses hashing and storage. Feature reuse cannot replay answer text.
- One in-memory LRU bounds all sessions together by bytes and 64 entries. Oversized features bypass insertion without evicting the existing working set. Sessions cannot read each other's entries but can compete for space. IDs are caller-managed namespaces inside a trusted local worker. Use separate processes for mutually untrusted clients.

## Evidence and replay

[The timed driver](probe.py) runs one active request at a time across two resident release workers, one unchanged and one with caching. It rotates through all six orders of off, cold and repeat. It samples physical footprint every 10 ms, records lifetime peak separately and excludes one warmup per case and arm. The same question is used for each timing comparison. [Separate checks](check.py) vary the question, session, media and cache pressure, including a four-request batch. [Synthetic checks](CacheChecks.swift) cover ordering, geometry, failed encodes, bypass, and entry-count eviction.

[Untimed instrumentation](audit.py) hashes the complete input IDs, span boundaries and visual FP32 bytes before submission. They matched in all 36 comparisons. Audio is checked separately. Repeated decoding of the same AAC soundtrack produced different PCM hashes even within the original worker. Six comparisons had different PCM hashes between workers. Whenever PCM matched, encoded audio matched exactly. Changed audio and timestamps must reach the model, and output parity is checked even when PCM differs.

From the checkout root, rescore with Python or run on the M5 with the local checkpoint. The full benchmark suite runs this probe. The plan checks archived results. The [reverse patch](cache.patch) reconstructs the earlier media worker for the historical overlap and reuse trials.

~~~sh
dir=evals/m5-air/second-pass/features
python3 -B "$dir/score.py"
python3 -B "$dir/score.py" "$dir/confirmation"
bash "$dir/replay.sh"
~~~

Build the release worker from the checkout root. Supply one JSON array per line. The reset command clears only the named session.

~~~sh
.build/release/lfm3-check --media-batch --media-cache-mib=16
~~~

~~~json
[{"cacheSession":"demo","image":"scene.png","prompt":"What is in the foreground?"}]
[{"cacheSession":"demo","image":"scene.png","prompt":"What is in the background?"}]
{"clearMediaCache":"demo"}
~~~

The worker accepts 0–64 MiB. Zero or no flag disables caching. A session must have 1–128 UTF-8 bytes. Enabled replies include aggregate per-batch hits, misses, evictions, oversized bypasses and current worker occupancy.

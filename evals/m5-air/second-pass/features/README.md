# Session-scoped visual feature caching

[Enable a cache budget and session ID](../../../../docs/USAGE.md#repeat-media) to reuse visual features on repeat questions. The worker still processes the question, soundtrack and any separate audio.

## Release worker

The [release measurements](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/features/integrated/features.csv) used the same binary in two processes. Each row gives median milliseconds from batch preparation to the first generated token ID over six rounds per arm after warmup. Cold means the model was warm and the cache empty. All 48 repeats beat caching off.

| Input | Off | Cold | Repeat | Saved |
|---|---:|---:|---:|---:|
| Shapes, 512 px | 155.5 | 155.0 | 112.0 | 28.0% |
| Invoice PNG | 1,132.9 | 1,130.4 | 637.0 | 43.8% |
| Video with sound, 8 samples | 303.6 | 303.3 | 244.5 | 19.5% |
| Video with sound, 7 samples | 270.9 | 270.4 | 216.4 | 20.1% |
| Digit OCR, 768 px | 357.4 | 355.8 | 259.4 | 27.4% |
| Highlighted row, 1080p | 1,137.0 | 1,122.5 | 626.3 | 44.9% |
| Spoken question + invoice PNG | 1,206.5 | 1,188.2 | 728.9 | 39.6% |
| Spoken question + invoice JPEG | 1,210.2 | 1,191.5 | 733.4 | 39.4% |

All [36 state checks](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/features/integrated/checks.csv) passed. Seven comparisons had different decoded PCM. All arms misread the [digit image](../../repro/fixtures/code768.png) as `4567` instead of `7352`. The timings include that error. HTTP delivery and final response time are separate measurements.

## What is safe to reuse?

The [MLX-VLM feature cache](https://github.com/Blaizzy/mlx-vlm/pull/913) demonstrates reuse of projected vision outputs across turns. [vLLM's media documentation](https://docs.vllm.ai/en/latest/features/multimodal_inputs/#cached-inputs) describes including the input and processor settings in cache identity and warns about caller-supplied media identifiers. The [original MetalE probe](../../experiments/README.md#3-reuse-visual-features) used one private stream and cleared the whole cache on overflow.

[VisualCache.swift](../../../../Sources/Runtime/VisualCache.swift) and [the media worker](../../../../Sources/Runtime/MediaBatch.swift) retain only the raw FP32 projected vision rows and token count. The model and preprocessing configuration are fixed for the worker lifetime. Changing either requires a new worker.

- A still image uses SHA-256 of the same file bytes passed to the decoder. A different pathname can hit. A same-size replacement at the same path with the same modification time misses.
- Native video uses the ordered pair of resized RGB frames and grid dimensions. The final odd frame is repeated as in the normal encoder. Explicit sampled stills use a separate key space. Movie reading, frame selection and resizing still run on every request.
- The worker rebuilds timestamps, sound, external WAV questions, prompts, span positions and generation state on every request. An anonymous request bypasses hashing and storage. Feature reuse cannot replay answer text.
- One in-memory LRU bounds all sessions together by bytes and 64 entries. Oversized features bypass insertion without evicting the existing working set. Sessions cannot read each other's entries but can compete for space. IDs are caller-managed namespaces inside a trusted local worker. Use separate processes for mutually untrusted clients.

## Evidence and replay

[The timed driver](probe.py) runs one active request at a time across two resident release workers, one unchanged and one with caching. It rotates through all six orders of off, cold and repeat. It samples physical footprint every 10 ms, records lifetime peak separately and excludes one warmup per case and arm. The same question is used for each timing comparison. [Separate checks](check.py) vary the question, session, media and cache pressure, including a four-request batch. [Synthetic checks](CacheChecks.swift) cover ordering, geometry, failed encodes, bypass, and entry-count eviction.

[Untimed instrumentation](audit.py) hashes input IDs, span boundaries and visual FP32 values. The audio check compares encoder output when decoded PCM matches. Repeated AAC decoding can produce different PCM even in the same worker.

The [original timings](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/features/features.csv) and [state checks](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/features/checks.csv) are CI controls. Rescore those and the release worker from the checkout root. Run the final command on the M5 with the checkpoint to collect new measurements. The [reverse patch](cache.patch) reconstructs the earlier worker for the historical overlap and reuse trials.

~~~sh
dir=evals/m5-air/second-pass/features
python3 -B "$dir/score.py"
python3 -B "$dir/score.py" "$dir/integrated"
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

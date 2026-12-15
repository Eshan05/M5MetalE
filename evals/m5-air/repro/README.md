# Reproducing the M5 Air measurements

Run commands from the repository root. Choose the smallest check that answers your question.

| Question | Command or input |
|---|---|
| Do the current charts and tables match their data? | [Run the offline checks](../README.md#verify-the-published-results). |
| Can I reconstruct the historical report? | Use the verified runs archive and the original model store below. |
| How does this revision perform? | Collect fresh samples in a new directory. Keep them separate from historical measurements. |

## Environment

The original machine was an M5 Air with 24 GB of unified memory, macOS 26.6, Swift 6.3.3 and Ollama 0.40.19. The reference environment uses CPython 3.12.16 on arm64. The Python lock is for MLX and reference checks. The replay and benchmark clients use the standard library.

Use the installed Ollama model store or set OLLAMA_MODELS to its absolute directory. The [checkpoint manifest](../../long-context/manifest.json) pins the manifest and tokenizer by SHA-256. The replay needs the tokenizer to decode raw IDs. Inference also needs the model blobs. If the store is missing, the [model setup](../../../README.md) explains the download. A moving latest tag may resolve to a different revision. Preserve the original store if the hashes differ. These commands never pull weights.

~~~sh
uv venv --python 3.12 .venv-ref
uv pip install --python .venv-ref/bin/python -r evals/requirements-macos.txt
uv pip check --python .venv-ref/bin/python
r=evals/m5-air/repro
out=$(mktemp -d "$HOME/Dump/Scratch/metal-check.XXXXXXXX")
archive="$HOME/Dev/Data/MetalEngine/m5-air-202612/runs.zip"
~~~

With a populated uv cache, add --offline to the first two commands. The usual reference checks are below. Use a fresh checkout for the last three commands because they write ignored arrays under evals/reference/.

~~~sh
zsh evals/multimodal/run.zsh "$out/mm"
swift evals/multimodal/video.swift "$out/native-video"
.venv-ref/bin/python -B evals/reference/preprocess_reference.py
.venv-ref/bin/python -B evals/reference/vision_reference.py 14 22 evals/reference/image_test_patches.bin evals/reference/vision_mlx_1422.npy
.venv-ref/bin/python -B evals/reference/image_logits_reference.py
~~~

## Rebuild the historical report

To rescore the [original extracts](https://github.com/Eshan05/M5MetalE/tree/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air) offline, use a clone containing commit `b942557`. This reads the data without switching branches or replacing local files.

~~~sh
python3 -B evals/m5-air/report.py
~~~

To rebuild the same report from raw measurements, use the environment above and the archive below.

The private December 2026 archive lives under ~/Dev/Data/MetalEngine/m5-air-202612 on the measurement machine. On another Mac, obtain the original runs.zip from the archive owner and set the archive variable to that copy. No public download is configured. Archive [checksums and sizes](archives.json) travel with this release.

~~~sh
python3 -B "$r/rebuild.py" "$archive" "$out/replay"
cat "$out/replay/report.txt"
~~~

The command verifies the archive, checkpoint and [fixture digests](fixtures.json) before regrading both engines’ answers. It reconstructs ten JSONL extracts, the partial-batch CSV, eight endurance summaries and two charts. Active reference files are checked directly. [SHA-256 checksums](report-sha256.json) pin the retired outputs and the printed report to a verified replay at `b942557`. Three early endurance summaries gained additional fields in that replay. Their original fields matched. Leave Python assertions enabled.

| Published evidence | Source in runs.zip | Processing |
|---|---|---|
| CLI, prepared context and decoder | cli/, prepared.jsonl and decode.jsonl | Warm-up rules, rounded gaps and generated ID digests in [rebuild.py](rebuild.py) |
| Image and mixed latency, sampled and peak memory | media.jsonl | Preserve run order, tokens, answers and timing boundaries. [report.py](../report.py) separates OCR errors. |
| Quality | native.jsonl, ollama.jsonl, quality.jsonl | Decode token IDs as needed and compare all regraded rows using [grade.py](grade.py). |
| Batch throughput | batch.jsonl, concurrent.jsonl and batch/ | Check paired token digests, elapsed time and completion times. |
| Speech | speech/0–9.jsonl | Exclude warm-ups. Keep failed attempts and report the voice follow-up separately. |
| HTTP and agent runs | http.jsonl and agent.jsonl | Hash answers or retain task, timing, status and tool names. |
| Early 32K endurance | soak.jsonl, oll.jsonl, states.jsonl, first18.json, prior.jsonl and cache.json | [Early scorer](legacy.py) uses 127 intervals per reply. Cache counts come from the original server log. |
| Later 32K endurance | Per-layout tokens.jsonl and counters.jsonl | [Current scorer](../score_endurance.py) and [plotter](plot.py) |

The companion history.zip preserves experiment code, intermediate data and speech WAVs. It is optional for the report. Add --history followed by the path to history.zip to verify the frame counts and PCM format of all 260 speech recordings, including warm-ups. Both archives may contain local paths, outputs and third-party media. Keep them private. Historical source snapshots include rejected kernels and machine-specific launchers. Inspect them as evidence. The supported commands never execute archived code. Original build caches, model weights, Instruments traces and environments are outside this package.

## Collect fresh measurements

For the README workloads use the [original clients linked against the current release](../historical/). The commands below are diagnostics. In particular the text batch diagnostic uses an ungrouped BF16 path and a different timing boundary from the NVFP4 scheduler result.

Build the benchmark executable and speech probe with the current checkout. Each command below creates its own directory. Add --blocks for repeats. Each non-speech observation uses a fresh process, an untimed warm-up and one timed batch. The arms alternate order by block and case. The Ollama arm starts and stops a dedicated loopback server with one slot per request. It uses temperature zero, seed 42 and a 4K context.

~~~sh
zsh "$r/build-speech.zsh"
python3 -B "$r/collect.py" media "$out/images" --archive "$archive" --arms native ollama --blocks 2
python3 -B "$r/collect.py" quality "$out/quality" --case mixed-amount --arms native ollama
python3 -B "$r/collect.py" burst "$out/burst" --arms native serial
python3 -B "$r/collect.py" mixed "$out/unequal" --width 3 --arms native serial
python3 -B "$r/collect.py" reordered "$out/four" --archive "$archive" --arms native serial ollama
python3 -B "$r/collect.py" video "$out/video" --arms native serial
python3 -B "$r/collect.py" speech "$out/speech" --case 1 --arms native ollama --follow-up
~~~

- **Inputs** come from [cases](cases/). The checkout carries 22 synthetic inputs. Six ChartQA images and two Earth images require runs.zip. The full quality suite uses all 26 cases when --case is omitted. Use --archive consistently across comparisons because it also selects the original media warm-up instead of the synthetic one. Treat these cases as previously seen development data under the [split policy](../../README.md).
- **Batching** uses burst for equal text limits, mixed for unequal text limits, four for spoken questions with images and reordered for the alternate submission order. Use --width 2, 3 or 4. Serial and native outputs must have identical token IDs when both are selected. The historical video suite pins `frames: 2` for the original still-image workload and has no Ollama arm. The separate [native video check](../../multimodal/video.swift) builds H.264 and 1080p HEVC movies with AAC sound from the local fixtures and verifies presentation order, hardware decoding on the M5, an odd tail, soundtrack timing, transcription and WAV routing. It writes requests, replies and accuracy.json to the specified directory. The Samantha system voice reads the same end-color question twice with and without the soundtrack. A typed control keeps the soundtrack. Blue is correct in all three cases. The two controls must pass. The spoken question with the soundtrack has previously returned Red, so the suite reports that answer separately and protects a passing result in subsequent snapshot comparisons.
- **Timing** is in results.jsonl. Divide count by wall seconds for delivered tokens per second. The native diagnostic reports firstTokenMS and opt-in tokenTimesMS from its own clock. Video sampleTimes are frame positions in seconds. Ollama firstTextMS measures client receipt of visible text. Compare end-to-end wall times separately. Memory samples are milliseconds since start, current physical MB and process lifetime peak MB at roughly 10 ms intervals. A peak includes startup and warm-up. A p95 describes sampled footprint within a request. The monitored process is the native worker or the Ollama model runner.
- **Speech** records a warm-up at index zero, then 12 passages unless filtered. The original eight-block plan includes three temporary CPU load workers in blocks 1, 2, 4 and 7. The default single block has no added load. The two-block --follow-up uses the American English prompt and a length-dependent budget without added load. Compare first, total, duration and playback deficit in seconds. The first chunk requires 1,440 samples at 24 kHz. WAV files are written after timing. Inspect speech content separately.
- **Interpretation** uses the current diagnostic path and installed binaries. Its precision, memory lifetime, warm-up, release revision and transport can differ from earlier specialized drivers. A successful smoke run establishes operability. Repeat measurements with matched settings and quality before making new performance claims. Consult the [benchmark guide](../README.md) for CLI, HTTP, OpenCode, profiling, architecture experiments and longer replays.

## Optional endurance counters

macOS IOReport counters are device-wide and depend on private channel names. Check availability before a 15-minute measurement. The standard endurance runner still works without counters.

~~~sh
python3 -B "$r/counters.py" --check
M5_COUNTERS=1 zsh evals/m5-air/endurance.zsh "$out/endurance"
python3 -B evals/m5-air/score_endurance.py "$out/endurance/soak.jsonl" \
    --counters "$out/endurance/counters.jsonl"
~~~

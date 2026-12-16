# Benchmark a revision on the M5 Air

Start with [protocol v4](PROTOCOL.md) for the comparison design, metric definitions, statistical rules and release checks.

Use a new output directory for each run. Start from the checkout root. The benchmark command snapshots the working tree, including local source edits, and builds in a disposable copy. It never updates published results, downloads a model or records the microphone.

~~~sh
./scripts/check.sh                    # Offline CI and CLI bundle
./scripts/check.sh --m5               # Also exercise real inference and media
out=$(mktemp -d "$HOME/Dump/Scratch/metal-bench.XXXXXXXX")
./metal benchmark smoke "$out/smoke"
./metal benchmark regression "$out/regression"
./metal benchmark release "$out/release" --package /path/to/MetalEngine-macos-arm64.tar.gz --baseline /path/to/previous/snapshot.json
# The older diagnostic commands are available separately.
python3 -B scripts/benchmark.py plan "$out/plan"
python3 -B scripts/benchmark.py full "$out/first"
python3 -B scripts/benchmark.py full "$out/next" --baseline "$out/first/snapshot.json"
~~~

| Command | Evidence |
|---|---|
| `smoke` | Packaged CLI checks plus five requests on each of MetalEngine, Ollama and MLX-VLM. Four have reference answers. The fifth checks a fixed 128-token output budget. Use this to verify the setup. |
| `regression` | Repeated M5 comparisons, token ID checks, forced replay, video and HTTP scheduling. Use a prior regression snapshot with `--baseline`. |
| `release` | Requires a trusted tag archive with the adjacent SHA-256 file. Runs full diagnostics and the repeated comparison including head and cache controls. Only this tier produces release evidence. |
| `plan` | Builds the full request schedule, checks models, media inputs, tools, prompts and reference scores, and compiles benchmark clients. It collects no new timings. |
| `full` | Repeats the cross-engine workloads, runs the release clients and one 15-minute endurance session, checks the current kernels, and compares metrics and answers. Reserve several hours on an otherwise idle machine. |

## Measure the harness without inference

~~~sh
python3 -B evals/benchmarks/harness_cost.py "$out/harness"
~~~

Use a new directory on macOS. The [harness benchmark](harness_cost.py) exercises the production timer, memory sampler, IOReport channels, process checks and estimators. It uses synthetic workers, an isolated Unix socket and in-memory observations. It reads existing build artifacts for the optional checksum timing. It never launches an engine or creates release evidence.

Read `costs.json` alongside the raw observations. Positive paired differences mean the sampler or curl took longer. The intervals resample whole alternating pairs within this session. Each stream has 128 pieces sent in a burst or paced at 1 or 10 ms. Compare the receiver's measured rate with the producer's actual timestamps. The separate idle cadence check uses a sleeping child. The HTTP control compares the previous curl transport with the current in-process llama.cpp adapter receiving the same synthetic response.

`queriesMS` times three power and thermal checks and two process-tree reads per observation without retries. The component timings overlap. The statistics test times matrix analysis and prior-snapshot resampling separately, excluding setup, diagnostic panels and rendering. Worker loading, GPU interference and model warmup require a separate live test.

## Measure real worker costs

With the release worker already built, a pinned local Ollama store and the MLX environment below, run on AC power with Low Power Mode off.

~~~sh
python3 -B evals/benchmarks/worker_cost.py "$out/workers"
~~~

This [diagnostic](worker_cost.py) runs twelve balanced pairs of fresh MLX workers across four precision profiles. It checks input lengths, token counts, answer digests and grades with and without a private Python bytecode cache. The cache comes from the same version check used by the benchmark runner. Its creation time and size are in `setup.json`. The temporary files disappear at the end of the run.

`groups.jsonl` records start through warmup, request latency, lifetime peak footprint and teardown. For MLX text workers the Python import, model load and precision setup times are parts of startup. Ollama reports its own load time. MetalEngine signals readiness after model initialization. These internal boundaries differ across engines.

`summary.json` also compares three fresh processes with one process handling three requests in sequence for each of MetalEngine, Ollama and MLX-VLM. The text sequence repeats a short control around a code request. The media sequence covers image, speech plus image and transcription. Inspect changed outputs, missing cache-miss evidence and inherited memory peaks. Each sequence runs once. Reuse is diagnostic only and cannot supply release evidence.

## Reading a result

For smoke, regression and release, read [the protocol](PROTOCOL.md#analysis-and-failures). The following describes the older `full` diagnostic report under `diagnostics/` in release runs.

Open `summary.md` for the current value, the change from the selected prior run and the change from the checked-in measurements. Positive means larger. Lower latency, memory and energy are preferable. Each snapshot records the commit, dirty flag, source digest, workload digest, checkpoint identities, OS and tool versions. Compare the power state in `power.log` before attributing a change to code.

- A passing run requires complete scheduled engine results, valid counters, matched fixed token budgets, required control answers and the applicable parity checks. Full runs compare against archived case identities. A previously passing answer that fails or disappears also fails the run. Existing misses remain visible. Open-ended speed prompts have no semantic grade.
- Use a previous **successful** snapshot from the same mode, chip, checkpoint and workload. Changed runtime versions are reported. A new comparison series starts without `--baseline`. Performance differences are advisory while variance is being established.
- `plan.json` records the intended coverage. `completed.json` records finished stages. A failed process or missing passing `snapshot.json` means the run cannot serve as a baseline. Inspect the stage logs and raw JSONL locally. Keep archives, prompts, answers, recordings and worker logs private.
- [Published checks](published.py) validate the historical README tables and headline figures against saved observations. CI checks the [chart data](../m5-air/charts.py) and flags source drift. Refresh claims only from a reviewed release report. An offline pass establishes consistency with the archive only.

All measured tiers run the [native video check](../multimodal/video.swift) with the Samantha system voice, verify H.264 and HEVC hardware decoding, and record three end-color answers in the snapshot. The check requires all three end-color answers and verifies that moving the same speech between two scenes changes the answer. The timed panel scores each case separately. The [Apple Speech and Dictation comparison](../multimodal/listen-latency.md#optional-apple-controls) is optional because it depends on installed locale assets.

## Native video with audio

The [timed video panel](video_panel.py) supplements the four silent comparisons in protocol v4. Regression runs two rounds (16 requests), release runs ten (80 requests) and smoke retains the original routing checks. Each request uses a fresh worker after a text warmup. The summary reports complete response latency, peak worker memory, device energy and answer counts. A buffered video reply has no client-observed first-token time.

| Case | Test |
|---|---|
| `av-transcript` | Transcribe the embedded narration in a four-second H.264 movie. |
| `av-typed`, `av-spoken`, `av-muted` | Ask about the final background color by text, by WAV with narration, then by WAV with the movie muted. |
| `av-order-hd` | Identify both colors in order in a 1080p HEVC movie with audio. |
| `av-early`, `av-late` | Identify the color during speech. The same 20-second scene changes from red to blue at 10 seconds. The same utterance starts at 3 or 13 seconds. |

MetalEngine must report hardware decoding, ordered frame-pair timestamps and the expected soundtrack and question routing. Only `av-muted` also runs on MLX-VLM. Its adapter reads frames, timestamps and a separate WAV, omitting embedded audio. The current Ollama and llama.cpp adapters have no matching movie path. Transcription and order require the exact normalized words. Color answers require a single matching color. A scored miss stays in the latency distribution. Losing prior correct answers fails comparison.

The Swift generator uses the pinned movie and speech clip plus macOS Samantha. Keep `video-fixtures/` beside the local snapshot for byte-identical reruns. With only the snapshot, the runner regenerates the files and skips cross-build timing deltas for any changed media hashes. Prior v4 snapshots without these cases establish no native video timing comparison. Sanitized trials and hashes travel in `diagnostic-trials.json`. Keep generated media and raw replies local.

## Full coverage

The full diagnostic suite runs 412 requests in the main matrix, a separate [72-request context sweep](../../docs/PERFORMANCE.md#decode-speed-by-context-length), 144 [public subset requests](#single-observations-and-public-subsets) and the original benchmark clients. Engine order alternates. The matrix uses warmed processes, reports worker lifetime physical peak and sampled within-request p95, and estimates GPU, CPU and DRAM energy from device counters. Energy is mJ per output token for text and mJ per completed request for media. See the [measurement notes](../../docs/PERFORMANCE.md) for original timing boundaries.

| Area | Checks and controls |
|---|---|
| Text and cache | All three engines process short, 2,049 and 32,585-token inputs. Seven frozen long-context cases check facts. Native tests compare logits, interleaved chats, shared prefixes, eviction, near-limit continuations and both CLI heads. The [public streaming comparison](../m5-air/mlx-vlm-32k/) requires six pairs, scored separately from the original generator. |
| Concurrency and delivery | [Packaged HTTP checks](../m5-air/http/) compare four simultaneous clients, late arrival, stream gaps, output hashes, cancellation and queue refill, and exercise native routes. [Release clients](../m5-air/clients/) measure batch, partial widths, overlapping media, HTTP, OpenCode tasks, CLI, prepared decode, media, speech, quality and long prompts. MLX-VLM adds matched batch sizes and output budgets. Its batch wall rate has a separate timing boundary. |
| Multimodal and quality | Images, OCR, charts, conflicting evidence, spoken questions and transcription across the three engines. The silent video comparison supplies MLX-VLM with sampled frames and timestamps. Native movie checks include synchronized audio. No Ollama MP4 measurement is inferred. The 22 archived document questions, 20 regression cases and 40 development controls are scored separately. |
| Speech | Replayed live packets, name accuracy, native synthesis and waveform checks. The MetalEngine/Ollama client times first audio and completion. MLX-VLM measures whole-waveform generation only. |
| Production checks | [Shader and Swift probes](probes.sh) test attention, convolution, vision, projections, weight unpacking, prefixes, tokenizer and document selection. The [visual cache](../m5-air/features/) runs timed release requests and separate instrumented checks. |

## Provision a dedicated runner

Use a base Apple M5, Apple Command Line Tools with Swift 6.3, Python 3.12+ with assertions enabled, Git, Ollama and a local [pinned model store](../long-context/manifest.json). The original comparison used macOS 26.6 and Ollama 0.40.19. Set `OLLAMA_MODELS` to the absolute store path if needed. The full plan also needs OpenCode, the macOS Aman and Samantha voices and the private [runs.zip media fixtures](../m5-air/repro/). Set `METALENGINE_ARCHIVE` to the absolute path of runs.zip. The default directory is `~/Dev/Data/MetalEngine/m5-air-202612`.

Set `MLX_VLM_HOME` to the prepared environment, default `~/Dev/Tools/mlx-vlm`. It contains `.venv/bin/python` and `models/lfm3-omni`. To prepare a **new** environment on the same APFS volume as the model store, obtain the [pinned upstream chat template](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/8a1db8d1217a2d50931d2b2e65038c9b362e2a83/chat_template.jinja) and run the following once.

~~~sh
export MLX_VLM_HOME="$HOME/Dev/Tools/mlx-vlm"
uv venv --python 3.12 "$MLX_VLM_HOME/.venv"
uv pip install --only-binary :all: --python "$MLX_VLM_HOME/.venv/bin/python" -r evals/benchmarks/requirements-macos.txt
python3 -B evals/benchmarks/prepare_mlx.py /path/to/chat_template.jinja
~~~

The converter clones the local tensors, adapts their names and metadata, verifies the conversion and refuses to replace a model. Model changes invalidate the pinned comparison.

For release, place `llama-server` on PATH and point `METALENGINE_GGUF` at a directory containing [the pinned text.gguf and media.gguf](../../docs/PERFORMANCE.md#llamacpp). The default is `~/Dev/Data/MetalEngine/gguf`. Provision the public panel below before running the release tier. The release tier needs all full-suite dependencies.

## GitHub Actions

[Hosted CI](../../.github/workflows/ci.yml) builds both executables and checks the unpacked Apple Silicon CLI on PRs and pushes to master. A version tag such as `v0.2.0` stores a tested CLI archive and SHA-256 file for 30 days. Weights and notarization are excluded.

[M5 benchmarks](../../.github/workflows/benchmarks.yml) runs manually on protected master. Dispatch it for each trusted revision to measure. Configure the `m5-benchmarks` environment with approval and branch restrictions and install the GitHub CLI on a dedicated, isolated runner labeled `self-hosted`, `macOS`, `ARM64`, `m5`. Restrict runner access to this trusted workflow outside the repository. Public PR jobs must never execute on the personal benchmark machine.

For a release, dispatch `release` while protected master points to the tagged commit. Supply the tag and the successful tag-push CI run ID. A hosted job verifies provenance, the approved M5 job measures that artifact with read-only permissions, and a separate hosted job fetches it again, checks the report and creates a draft for manual review. No workflow publishes it automatically.

For smoke and regression, an empty baseline selects the latest successful same-tier v4 run within the last 100 successful manual master runs. An explicit run ID pins the comparison. A first run cannot claim regression coverage.

For the initial comparison, dispatch `reference` on a checkout with unchanged v0.1.0 runtime sources. The job downloads and checks that specific published archive. Use the successful reference run ID as the first release's baseline. Thereafter, leave the release baseline input blank. The workflow requires the latest published release's snapshot and package digests and rechecks the release before drafting. Keep [allowlisted evidence](PROTOCOL.md#evidence-and-release-review) outside Actions beyond its 90-day retention. [Promote approved measurements](PROTOCOL.md#updating-public-figures) separately.

## Single observations and public subsets

The [inventory](../INVENTORY.tsv) separates experimental configurations, published trials, input checks and answer grading. A run covers only the cases recorded in its plan and completed logs. The full job adds 144 scored requests on external data. Provision the panel once on the dedicated M5. Only the preparation step downloads data.

~~~sh
panel="$HOME/Dev/Data/MetalEngine/public-v1"
python3 -B evals/benchmarks/public_cases.py "$panel"
~~~

The runner reads `METALENGINE_PUBLIC` or the directory above. It verifies dataset revisions, the manifest and each media digest. Missing inputs stop the plan. A changed conversion or prompt requires reviewing a new baseline. The first run with the external panel needs a new baseline series. The release and reference jobs also require a reserved panel. Prepare it once, review the manifest and set `METALENGINE_HOLDOUT_SHA256` in the runner environment to the printed SHA-256. Set `METALENGINE_HOLDOUT` if its directory differs from the default sibling of the development panel.

~~~sh
python3 -B evals/benchmarks/public_cases.py "$HOME/Dev/Data/MetalEngine/holdout-v3" --holdout
~~~

The reserve takes eight further single-instruction IFEval rows in round-robin rule order, RULER row 1 from each split, and four rows each of OCRBench and OmniBench starting at index 1 with the same strides as development. Clips exceeding the 20-second limit are skipped before scoring. These 25 questions use the same local grading rules and stay outside Git. Reuse the reviewed manifest across releases. Any change invalidates the series.

To measure one observation per distinct case with a tested package, use the private directory produced by a full run or the `diagnostics/` directory of a smoke run. The runner validates the packaged worker and shaders against the recorded digests. It also checks both model manifests and the current launch scripts. The 134 main requests include all eight context lengths. Video runs on MetalEngine and MLX-VLM. Main and external measurements use separate directories.

~~~sh
python3 -B evals/benchmarks/once.py "$out/full" "$out/once"
python3 -B evals/benchmarks/once.py "$out/full" "$out/public" --external "$panel"
python3 -B evals/benchmarks/observations.py "$out" "$out/report"
~~~

Use `$out/full` as the package directory for the export example. Use `--resume` on an interrupted comparison only when the package, cases and model digests match. The exporter removes prompts, media and responses. Native diagnostic clients link to a separate testing library. The shipping worker and its resource bundle are checked between stages.

To check the local CLI against the published measurements, run `python3 -B evals/benchmarks/published.py --current` from the checkout. It requires the same runtime sources, worker bytes and shader bundle. A separate rebuild can produce a different binary even with identical sources. Normal CI validates the published data and warns on changed runtime inputs so a new build can still be benchmarked.

The [supplemental exporter](details.py) reads the archived measurements, including the native batch and speech clients, packaged worker checks and earlier endurance records. Point `$out` at the original run containing `measurements/native`, `extra` and `full`. The [published extract](../m5-air/details.json) keeps offline rendering independent of the private archive.

~~~sh
python3 -B evals/benchmarks/details.py "$out" | cmp - evals/m5-air/details.json
python3 -B evals/m5-air/charts.py --check
~~~

### Diagnostic coverage

| Dataset | Selection and local scoring |
|---|---|
| [IFEval](https://github.com/google-research/google-research/tree/26d8ccdab6fec61b5c83ad6327ea8bda9e580288/instruction_following_eval) | First two single-instruction prompts for each of eight supported rules. One strict check per answer. |
| [RULER](https://huggingface.co/datasets/lighteval/RULER-32768-Qwen-3) | Multikey, multivalue and variable tracking at nominal 4K, 16K and 32K. First row in each split. All target values must appear. The measured input count uses the engine tokenizer. |
| [OCRBench](https://huggingface.co/datasets/echo840/OCRBench) | Twelve test rows starting at zero with stride 83. Lowercase, collapse whitespace and check answer containment. |
| [OmniBench](https://huggingface.co/datasets/m-a-p/OmniBench) | Twelve train rows starting at zero with stride 95. Exclude row 1045 because its 30-second audio exceeds the 20-second limit. Score a single choice letter with an optional final period. |

These are fixed development subsets with local scoring. The full summary lists which questions each engine alone got right in each pair and which questions all three missed. Case identifiers must match the plan for every engine. See the [selection code](public_cases.py) for pinned revisions, output limits and rules. Keep dataset payloads and individual responses outside Git.

## Recovering measurements

The [pre-retirement revision](https://github.com/Eshan05/M5MetalE/blob/eb0c53edf0f61e1a2d8d8483ee9f6098ce8ba600/evals/benchmarks/README.md#recovering-measurements) preserves the experimental patch chains and recovery instructions. Current jobs require only the checked-out sources, tools, checkpoint and evaluation inputs. Older snapshots still supply matching measurements. Retired experiments no longer count as missing results.

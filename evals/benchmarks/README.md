# Benchmark a revision on the M5 Air

Use a new output directory for each run. Start from the checkout root. The benchmark command snapshots the working tree, including local source edits, and builds in a disposable copy. It never updates published results, downloads a model or records the microphone.

~~~sh
./scripts/check.sh                    # Offline CI and CLI bundle
./scripts/check.sh --m5               # Also exercise real inference and media
out=$(mktemp -d "$HOME/Dump/Scratch/metal-bench.XXXXXXXX")
python3 -B scripts/benchmark.py smoke "$out/smoke"
python3 -B scripts/benchmark.py plan "$out/plan"
python3 -B scripts/benchmark.py full "$out/first"
python3 -B scripts/benchmark.py full "$out/next" --baseline "$out/first/snapshot.json"
~~~

| Command | Evidence |
|---|---|
| `smoke` | Packaged CLI checks plus five requests on each of MetalEngine, Ollama and MLX-VLM. Four have reference answers. The fifth checks a fixed 128-token output budget. Use this to verify the setup. |
| `plan` | Builds the full request schedule, checks models, archives, tools, prompts, historical patches and reference scores, and compiles benchmark clients. It collects no new timings. |
| `full` | Repeats the cross-engine workloads, runs the release clients and two 15-minute sessions for endurance and GPU token handoff, exercises the historical probes, and compares metrics and answers. Reserve several hours on an otherwise idle machine. |

## Reading a result

Open `summary.md` for the current value, the change from the selected prior run and the change from the checked-in measurements. Positive means larger. Lower latency, memory and energy are preferable. Each snapshot records the commit, dirty flag, source digest, workload digest, checkpoint identities, OS and tool versions. Compare the power state in `power.log` before attributing a change to code.

- A passing run requires complete scheduled engine results, valid counters, matched fixed token budgets, required control answers and the applicable parity checks. Full runs compare against archived case identities. A previously passing answer that fails or disappears also fails the run. Existing misses remain visible. Open-ended speed prompts have no semantic grade.
- Use a previous **successful** snapshot from the same mode, chip, checkpoint and workload. Changed runtime versions are reported. A new comparison series starts without `--baseline`. Performance differences are advisory while variance is being established.
- `plan.json` records the intended coverage. `completed.json` records finished stages. A failed process or missing passing `snapshot.json` means the run cannot serve as a baseline. Inspect the stage logs and raw JSONL locally. Keep archives, prompts, answers, recordings and worker logs private.
- [Published checks](published.py) validate the README performance tables and associated headline figures against the saved measurements. CI regenerates the [chart data](../m5-air/charts.py) in check mode and flags source drift. To refresh a claim, review a successful full run, keep its measured inputs and results, and update the source data, text and charts together. An offline pass establishes consistency with the archive only.

Both measured suites run the [native video check](../multimodal/video.swift) with the Samantha system voice, verify H.264 and HEVC hardware decoding, and record three end-color answers in the snapshot. A known missed answer appears under Unmet checks. Once an answer passes, losing it against that baseline fails the comparison. The [Apple Speech and Dictation comparison](../multimodal/listen-latency.md#optional-apple-controls) is optional because it depends on installed locale assets.

## Full coverage

The 412 requests in the main matrix are **in addition to** the original benchmark clients. Engine order alternates. The matrix uses warmed processes, reports worker lifetime physical peak and sampled within-request p95, and estimates GPU, CPU and DRAM energy from device counters. Energy is mJ per output token for text and mJ per completed request for media. See the [measurement notes](../../docs/PERFORMANCE.md) for original timing boundaries.

| Area | Checks and controls |
|---|---|
| Text and cache | All three engines process short, 2,049 and 32,585-token inputs. Seven frozen long-context cases check facts. Native tests compare logits, interleaved chats, shared prefixes, eviction, near-limit continuations and both CLI heads. The [public streaming comparison](../m5-air/mlx-vlm-32k/) requires six pairs, scored separately from the original generator. |
| Concurrency and delivery | [Packaged HTTP checks](../m5-air/second-pass/http/) compare four simultaneous clients, late arrival, stream gaps, output hashes, cancellation and queue refill, and exercise native routes. [Release clients](../m5-air/historical/) measure batch, partial widths, overlapping media, HTTP, OpenCode tasks, CLI, prepared decode, media, speech, quality and long prompts. MLX-VLM adds matched batch sizes and output budgets. Its batch wall rate has a separate timing boundary. |
| Multimodal and quality | Images, OCR, charts, conflicting evidence, spoken questions and transcription across the three engines. The silent video comparison supplies MLX-VLM with sampled frames and timestamps. Native movie checks include synchronized audio. No Ollama MP4 measurement is inferred. The 22 archived document questions, 20 regression cases and 40 development controls are scored separately. |
| Speech | Replayed live packets, name accuracy, native synthesis and waveform checks. The MetalEngine/Ollama client times first audio and completion. MLX-VLM measures whole-waveform generation only. |
| Historical experiments | [Replay scripts](history.sh) cover prefill, tiling, KV and attention, feed-forward kernels, [greedy selection](../m5-air/second-pass/head/), [final-layer prefill](../m5-air/second-pass/tail/), [Metal 4 submission](../m5-air/second-pass/submit/), [GPU token handoff](../m5-air/second-pass/resident/), [session-scoped visual features](../m5-air/second-pass/features/), profiling, speculative verification, batch variants, streaming audio and [six prototypes](../m5-air/experiments/). [Isolated checks](probes.sh) cover Swift and shader parity. Saved-only experiment records are rescored. Their old measurements never fill a missing current run. |

## Provision a dedicated runner

Use a base Apple M5, Apple Command Line Tools with Swift 6.3, Python 3.12+ with assertions enabled, Git, Ollama and a local [pinned model store](../long-context/manifest.json). The original comparison used macOS 26.6 and Ollama 0.40.19. Set `OLLAMA_MODELS` to the absolute store path if needed. The full plan also needs OpenCode, the macOS Aman and Samantha voices and the private [runs.zip and history.zip](../m5-air/repro/README.md) together. Set `METALENGINE_ARCHIVE` to the absolute path of runs.zip. The default directory is `~/Dev/Data/MetalEngine/m5-air-202612`.

Set `MLX_VLM_HOME` to the prepared environment, default `~/Dev/Tools/mlx-vlm`. It contains `.venv/bin/python` and `models/lfm3-omni`. To prepare a **new** environment on the same APFS volume as the model store, obtain the [pinned upstream chat template](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/8a1db8d1217a2d50931d2b2e65038c9b362e2a83/chat_template.jinja) and run the following once.

~~~sh
export MLX_VLM_HOME="$HOME/Dev/Tools/mlx-vlm"
uv venv --python 3.12 "$MLX_VLM_HOME/.venv"
uv pip install --only-binary :all: --python "$MLX_VLM_HOME/.venv/bin/python" -r evals/benchmarks/requirements-macos.txt
python3 -B evals/benchmarks/prepare_mlx.py /path/to/chat_template.jinja
~~~

The converter clones the local tensors, adapts their names and metadata, verifies the conversion and refuses to replace a model. Model changes invalidate the pinned comparison.

## GitHub Actions

[Hosted CI](../../.github/workflows/ci.yml) builds both executables and checks the unpacked Apple Silicon CLI on PRs and pushes to master. A version tag such as `v0.1.0` creates a draft release with the tested CLI archive and SHA-256 file. Weights and notarization are excluded.

[M5 benchmarks](../../.github/workflows/benchmarks.yml) runs manually on protected master. Dispatch it for each trusted revision to measure. Configure the `m5-benchmarks` environment with approval and branch restrictions and install the GitHub CLI on a dedicated, isolated runner labeled `self-hosted`, `macOS`, `ARM64`, `m5`. Restrict runner access to this trusted workflow outside the repository. Public PR jobs must never execute on the personal benchmark machine.

Blank baseline selects the latest successful matching suite among the last 100 successful manual master runs. Enter a run ID to pin a comparison, or `published` to start from the archive alone. A selected but unavailable artifact fails the job. Only the plan, stage list, summary and snapshot are uploaded for 90 days. Save accepted snapshots outside Actions for longer comparisons.

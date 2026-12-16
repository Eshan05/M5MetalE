# MetalEngine benchmark protocol v4

A public result belongs to one packaged worker, one workload and one machine configuration. A run can pass its correctness checks while running slower. The report distinguishes those outcomes.

[Runner setup](README.md#provision-a-dedicated-runner) · [Measurement code](measurement.py) · [Statistical rules](bench_protocol.py) · [Release verification](publication.py)

## Choose the evidence before measuring

| Tier | Repeated comparison | Additional checks | Intended use |
|---|---|---|---|
| Hosted checks | No inference | Build both executables, verify the archive, offline tests, historical tables and charts | Every PR and push to master |
| Smoke | 15 requests, one per supported cell | CLI, media, one HTTP scheduling comparison | Validate the installation |
| Regression | 85 requests, two to four per cell | 2K and 32K, silent video, tokenization, forced replay, two HTTP comparisons | Check a candidate against a prior snapshot |
| Release | 1,880 requests, ten or twenty per cell | Full diagnostic suite, ten HTTP comparisons, ten speech rounds, three 15-minute endurance sessions | Review a tagged archive on a dedicated M5 |

Main matrix counts exclude the additional 16 regression or 80 release [audiovisual trials](README.md#native-video-with-audio), warmups, calibration, diagnostic clients, 144 development requests and 75 reserved requests. Release adds three precision controls to each of 160 fixed-length blocks. The reference workflow uses this same release tier on the pinned v0.1.0 archive without creating a draft. The release tier includes the first endurance session from the full suite. Allow several hours. Stop if the machine is needed for other GPU work. Never merge interrupted runs or substitute a smoke result.

~~~sh
./metal benchmark smoke
./metal benchmark regression /path/to/new-results --baseline /path/to/previous/snapshot.json
# One-time bootstrap using the original v0.1.0 package and checksum
./metal benchmark release /path/to/reference --establish-baseline --package /path/to/v0.1.0/MetalEngine-macos-arm64.tar.gz
# Subsequent releases compare to the preceding published snapshot
./metal benchmark release /path/to/new-release --package /path/to/MetalEngine-macos-arm64.tar.gz --baseline /path/to/previous/snapshot.json
~~~

Run from a source checkout with Python 3.12 or later. Omit the output directory for a private timestamped directory under `.build/benchmarks/`. A supplied output directory must be new. Place the original SHA-256 file next to the archive. Use trusted packages only. A checksum verifies byte identity, not authorship. Release requires clean sources. The known v0.1.0 archive uses its original launcher in the isolated workspace and requires that commit in local Git history. The source digest identifies the input checkout before adaptation. The runtime digest binds the effective launcher, shaders, sources and agent files. Verification checks the pinned original launcher and runtime hashes for that archive only. Record the reference before changing runtime sources.

## What the comparison measures

- **Primary endpoint** · Elapsed client time for 128 generated tokens given the fixed 32,585-token code prompt. The report gives each engine’s median and the paired ratios. The 256 through 32K sweep varies one source excerpt. These are related workloads. Repetitions measure variation on those inputs, not generalization to new users.
- **Other endpoints** · First visible text, delivered decode rate, output gaps, worker and server memory, component energy, and response time for graded tasks. The matrix retains misses. A faster wrong answer is not evidence of better task completion. The larger development panel covers IFEval, RULER, OCRBench and OmniBench with [local subset scoring](README.md#diagnostic-coverage). Publish counts and disagreement cases together.
- **Configurations** · MetalEngine, native Ollama and MLX-VLM are the primary arms. Release adds the MLX NVFP4 head with affine Q8 global cache and a separately repacked llama.cpp checkpoint. INT8 and affine Q8 have different arithmetic. The protocol records the profiles separately. The main matrix compares silent video. A separate audiovisual panel compares the muted movie with a spoken question and measures embedded audio on MetalEngine. The transcription panel omits llama.cpp. Unsupported cells have no invented score.
- **Precision controls** · Fixed text adds MetalEngine with the BF16 head at the same INT8 global and FP32 sliding cache settings. MLX runs the four combinations of BF16 or NVFP4 head and BF16 or affine Q8 global cache, retaining BF16 sliding KV. The precision table estimates one factor at a time within an engine. No cross-engine pair claims identical cache arithmetic.
- **Reserved evaluation** · Score the separately pinned 25-case subset on all three primary engines. Check for duplicate identities, text-only prompts and identical media bytes across development and reserve. Once inspected these become regression cases. A fresh generalization study needs a new disjoint panel selected before measuring.
- **Input identity** · Hash prompt specifications, media bytes, checkpoint conversion and schedule. Match fixed input lengths and the 128-token cap. Regression and release compare rendered token IDs from the Swift tokenizer and MLX processor. Ollama and llama.cpp supply input counts. Equal counts alone cannot prove identical IDs. Compare configured runtimes, since transports, cache allocation and model implementations differ.
- **Isolation** · One fresh worker per observation, one unrelated text warmup capped at 12 tokens, one timed request. The first use of a media encoder can occur during the request. No cold process startup enters that clock. Supply a 32K context where configurable. MetalEngine disables text prefix reuse. Check Ollama debug logs for zero cached tokens and reject llama.cpp cache hits. MLX creates fresh generation state. Keep intentional warm-prefix, visual-cache, concurrent and sustained workloads separate.

## Measurement boundaries

The client starts its monotonic clock immediately before submitting work and stops when the complete response returns. This includes request preparation and transport. The llama.cpp adapter opens a fresh HTTP connection over its private Unix socket for each request. Protocol 4 starts a new series because earlier clients included curl startup and used a different sampling timer. First text is the first nonempty delivered piece. Compute decode as (N − 1) divided by time from first to last piece only when the observed event count matches the fixed token count. Reject a fixed-length trial on missing, coalesced, nonmonotonic or truncated events. Retain relative event times to rederive decode rate and p95 gaps. llama.cpp must supply an independent prediction count and zero cached prompt tokens. For fixed-length text, Ollama receives the rendered LFM3 prompt through raw generation to preserve whitespace events. Its chat endpoint handles natural responses and media. Ollama must prove the miss in its log. Record request-local cache construction separately from reported numeric zeros. Compare `startupWarmMS` from before worker launch through completion of the unrelated warmup, and `teardownMS` from worker shutdown through process exit. Both are outside the request timer. Raw `warmupMS` is adapter-specific and can include lazy initialization. The MLX version check primes Python import bytecode in a disposable, run-local directory. Workers can read this bytecode without sharing model objects, activations or KV state. Buffered media responses contribute wall time only. Internal kernel and prefill timers belong in diagnostics.

Report decimal MB separately for lifetime worker peak footprint including warmup, sampled worker RSS including mapped pages, and maximum sampled sum of persistent server process footprints. The latter includes Ollama’s parent, excludes the harness and may double-count shared pages or miss short-lived helpers. Check process membership before and after the request. A repeating macOS kqueue timer targets 10 ms between samples. Delayed ticks can still miss peaks. Within-request p95 memory or gaps are distinct from a percentile over independent trials.

Read device-wide IOReport CPU, GPU and DRAM deltas around submission and completion. Report mJ per request and divide by 128 for fixed text. Include prefill. Never infer wall-socket power or runtime-only consumption. Record a two-second idle reference and an on/off/off/on sampling comparison on MetalEngine as diagnostics. No automatic idle subtraction. Keep the machine idle otherwise. Read fresh AC and charging state through IOKit, Low Power Mode and thermal state through NSProcessInfo, and worker ancestry through libproc around observations. Release requires AC, normal power and a nominal thermal start with a ten-minute settling limit. These checks cannot rule out ambient temperature changes or competing workloads.

## Analysis and failures

1. Freeze the plan before collecting the paired matrix. Shuffle workloads within rounds and rotate engine order using a seeded Williams design. Complete cycles balance position and immediate predecessor. Short tiers can have partial cycles. The statistical unit is a matched block for the same case. Never treat tokens, memory samples or frames as independent runs.
2. Retain all trials in order. Report median, min, max and count. Show a cross-trial nearest-rank p95 only at 40 or more observations. Divide comparator latency, memory or energy by MetalEngine’s value. Reverse the ratio for throughput. Report the median of paired ratios. Skip ratios for missing pairs or nonpositive denominators.
3. At ten or more matched blocks, use 4,000 seeded paired bootstrap resamples for a pointwise 95% percentile interval. The provisional practical band is 0.97–1.03. An interval wholly above or below the band indicates improvement or regression. An interval inside the band indicates practical equivalence. Otherwise report inconclusive. Secondary metrics are exploratory, with no family-wide confidence guarantee. Large reports run up to four analysis workers after measurement. They reuse seeded index draws for equal sample sizes and keep each comparison’s data separate. Review time order and repeat independent sessions before generalizing a narrow effect. Change repetition counts in a new plan before collecting data.
4. Compare a successful prior snapshot only with matching protocol, tier, machine, memory, model hashes and workload. Estimate the ratio of medians by resampling each run separately using the same seed, interval level and practical margin. Require ten observations on both sides. Where a ratio is undefined or evidence is sparse, keep absolute deltas and classify the change as inconclusive. Each legacy aggregate counts as one observation. Report the complete HTTP, speech, live and sustained series separately. Never treat windows from one endurance session as independent sessions. These intervals describe within-run uncertainty and cannot isolate environmental drift. Flag tool and adapter changes. Missing required results, failed controls, lost passing answers, increased transcription errors or changed replay predictions fail the run. Raw speed deltas are advisory. An initial baseline cannot establish absence of regressions.
5. Report natural answers separately from deterministic replay. The latter computes full logits and argmax twice while consuming an archived token sequence. Require repeatable predictions and record disagreements with the archive. Feed the same token tape, including the archived 32K history, to MLX-VLM and MLX-Q8. Compare each full vocabulary with native logits, reporting maximum absolute error, RMSE and suppressed-token argmax disagreement. Check the tape, prompt hashes and native predictions against the prior build. Cross-engine distances are diagnostic until calibrated. Swift GPU time and MLX host forward time use different boundaries. Ollama and llama.cpp lack compatible logit traces in the current adapters. Report both all-attempt wall time and successful-only wall time for graded requests. Different success counts invalidate a successful-only verdict.
6. HTTP trials measure synchronized four-client bursts and a late long prompt against serial execution. Report gaps, last-client first text, and Jain’s index across per-client completion rates. These are burst results. The speech diagnostic records first playable PCM, buffer deficit, completion and synthesis rate. Its native client uses the continuous CLI’s English prompt and frame budget of `min(1600, 64 + 8 × prompt tokens)`, including template tokens. A frame-limit error invalidates the run. The historical 480-frame and alternate-voice probes remain separate. Waveform integrity does not grade naturalness. The endurance diagnostic compares the first and last five minutes of a repeated cached prompt, retaining all minute rates, token gaps and energy.

## Evidence and release review

[The driver](../../scripts/benchmark.py) snapshots sources. [The suite](suite.py) stages and verifies executables. [The experiment](experiment.py) coordinates adapters. [Diagnostics](diagnostics.py) keep separate Swift library clients out of CLI speed claims. [The report](publication.py) derives numbers without loading an engine.

Keep raw answers, event logs, recordings, private fixtures and the entire `diagnostics/` directory local. The public allowlist contains `plan.json`, `completed.json`, `trials.json`, `snapshot.json` and `summary.md`. Release adds `measurements.md` and `comparison.svg`. Include `diagnostic-trials.json` with sanitized measurements and checks. Supply `baseline.json` for all releases after the reference. The reviewer can rederive the matrix and reports with the matching checkout, archive, adjacent checksum and optional prior snapshot.

~~~sh
python3 -B evals/benchmarks/publication.py /path/to/evidence /path/to/MetalEngine-macos-arm64.tar.gz COMMIT [PRIOR_SNAPSHOT]
~~~

The verifier checks the archive, worker, planned coverage, summary calculations and rendered files. Raw diagnostic assertions depend on the trusted M5 runner. Inspect any changed environment, qualification failures, thermal shifts and counter anomalies before approving public claims. GitHub creates a draft only. Keep archived README data identified as historical until a reviewed release replaces it. Never mix a denominator from a different run into a new comparison.

## Updating public figures

After approval, check out the measured tag and supply its evidence directory, archive and checksum. Keep the downloaded baseline alongside the evidence. This operation verifies the release and writes the generated README regions, compact results, manifest and context chart. Review and commit those changes separately.

~~~sh
python3 -B evals/benchmarks/release_page.py /path/to/evidence /path/to/MetalEngine-macos-arm64.tar.gz "$(git rev-parse HEAD)" vX.Y.Z
python3 -B evals/benchmarks/published.py
~~~

The manifest starts with no current release. It fingerprints archived results independently. Hosted checks regenerate the promoted regions and chart from the compact extract. Release assets retain complete per-trial evidence. Recheck a downloaded snapshot against the manifest's file digest before auditing it. The old measurements remain explicitly historical.

## Changing the protocol

Add cases to the fixture set and independent coverage contract together. Add a runtime by defining its supported modalities, profile, isolation, measured boundaries and artifact checks. Include failure tests. Bump the protocol version for incompatible timer, scoring, precision, pairing or estimation changes. Start a new baseline series and retain the previous evidence. Preserve the original development panel separately from any future unseen holdout.

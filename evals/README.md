# Evaluation splits

[Benchmark and evaluation inventory](INVENTORY.tsv) · [Run the M5 suite](benchmarks/) · [Recover older measurements](benchmarks/#recovering-measurements)

The inventory groups active evaluations by purpose. A row can cover many cases. Use the [previous inventory](https://github.com/Eshan05/M5MetalE/blob/eb0c53edf0f61e1a2d8d8483ee9f6098ce8ba600/evals/INVENTORY.tsv) to trace retired experiments.

[Run the M5 benchmark suite](benchmarks/) for hardware measurements and comparisons against prior snapshots, Ollama, MLX-VLM and llama.cpp. See the [benchmark protocol](benchmarks/PROTOCOL.md) for release evidence.

Use one split per run and report each separately.

| Split | What belongs here | What a result can establish |
|---|---|---|
| Development | Kernel tuning, thresholds, prompt selection, exploratory failures and repeated performance probes | A candidate is worth testing further |
| Regression | Fixed compatibility checks, including previously observed failures | Whether behavior changed on known cases |
| Holdout | Previously unused source families evaluated once after freezing the candidate, scoring rule and inputs | Performance on those specific new families |

Once you inspect a holdout, treat it as seen. Move any case used for tuning to development. Keep a known failure as a regression and preserve its original expected answer. A rerun cannot restore holdout status. If you inspect a set outside this workflow, record it as development before another evaluation.

## EmbeddingGemma 2 on M5

[View the four-engine results and paired optimization tests](EMBEDDINGS.md)

With a local Ollama serving `embeddinggemma-2:440m` and a release build,
run `python3 -B evals/embedding_gemma.py --ollama-port 11434`. Use
`--cli /path/to/metal` to test an unpacked bundle. The check starts and stops
an isolated MetalEngine server. It leaves the supplied Ollama instance running.

Before comparing with Ollama, the check verifies that the CLI and HTTP retrieval
modes produce exactly the same vectors and token counts as manually formatted
inputs. It also checks per-document titles, ordered batches and rejection of a
query that exceeds the context limit after formatting.

The 40 development cases require matching token counts, 768-dimensional
unit vectors and cosine similarity of at least 0.995 against Ollama. They
include code, multilingual text, the 8,192-token boundary, PNG and JPEG images,
and joint image and text inputs. Short standalone queries must match grouped
execution exactly across the 16- and 32-row tiles and the 64-token cutoff,
including changed content at the same length and repeated lengths after plan eviction. The harness also checks request isolation,
batch order, authentication and input rejection. Timings are single observations.
Use a separate labeled corpus for retrieval quality.

### Compare embedding servers

Run `python3 -B evals/embedding_bench.py /path/to/new-results` with the local
checkpoint, an Ollama executable on PATH and a release build. Add
`--cli /path/to/metal` to measure an unpacked bundle. The harness starts
its own loopback servers in alternating order, one at a time. The first
request starts after server readiness and includes worker loading. Filesystem
and shader caches may be warm. Three short requests warm the text path.
The first image is separate from subsequent image requests.

Client latency includes HTTP and JSON response decoding. Four-client latency
spans the earliest start through the last response. The batch sends eight
queries in one request. The worker peak is the macOS lifetime physical
footprint through the indicated stage, excluding the HTTP parent.
Each workload uses the same inputs in each pair. The summary takes medians
within each fresh process, then reports engine medians and paired ratios.
Ratios above one favor MetalEngine. Intervals resample ten process pairs.
By default the 8,192-token stress case runs in the last two pairs and is
descriptive. Use `--repeat-limit` to include it in all ten pairs.
This local development comparison is separate from the release matrix.

### Queries during embedding jobs

Run the packaged builds against each other with the same local checkpoint.

```sh
python3 -B evals/embedding_contention.py /path/to/new-results \
  --control /path/to/prior/metal --cli /path/to/candidate/metal
```

Each of ten pairs starts fresh servers in alternating order. After warming the
model, the client measures an invoice, eight documents and an 8,192-token text
individually. It repeats each job and submits one or three short queries
15–76% of the way through the expected runtime. The test checks that the
requests overlap and that every vector and token count matches the standalone
response and the other build. Different short texts have matching lengths
to exercise dispatch-plan reuse.

Read `summary.json` for median and p95 client latency under load, median
indexing times with and without queries, cumulative worker peaks in decimal MB
and paired speedups. The 5% budget applies to the median paired change in
uncontended indexing time for each workload. Review the intervals separately.
The p95 is descriptive for 20 requests per case, including correlated bursts.
Preserve `setup.json` and `rows.jsonl` with the summary.

## Long conversations on M5

Run the local worker against 108 development turns. Each conversation starts in a separate process. Each later turn includes the model’s own replies, including mistakes. The worker uses the prepared decoder, NVFP4 output head and INT8 global KV. No server, external dataset or judge model is required.

~~~sh
swift build -c release --product lfm3-check
out=$(mktemp -d "$HOME/Dump/Scratch/metale-horizon.XXXXXXXX")
python3 -B evals/horizon.py "$out/results"
~~~

| Suite | Turns | What changes |
|---|---:|---|
| `knowledge` | 24 | Track routes, ownership, quantities, approvals and revoked identifiers over roughly 30K input tokens. Each dispatch includes 49 unrelated depot records. |
| `compact` | 24 | The same dispatch decisions and questions without the depot records. |
| `coding` | 20 | Maintain one SQLite sales report across changes to filtering, ranking, refunds and grouping. |
| `warehouse` | 20 | The same requests with the three live table definitions dispersed among 1,335 archived definitions. |
| `feedback` | 20 | The short schema with the last SQL preparation error, if any, included on the next turn. No fixture, score or reference answer enters the conversation. |

Repeat `--suite` to select specific conversations. The two families share prompts across conditions. Report the scores separately. Earlier errors can propagate across turns, so individual turns are correlated. The compact comparisons also change the answers retained in later history. These probes measure grounded recall and SQL revision, with no claim about general knowledge or repository-level software engineering.

Recall requires exact answers after trimming whitespace. The SQL grader compares ordered output with reference queries on seven in-memory databases including ties, empty sales, multiple refunds and shops without sales. It permits a single read-only SELECT or WITH query with a limited set of functions and a VM instruction budget. Truncated answers fail. Hidden cases are withheld from the model and available for inspection in [the generator](horizon_cases.py).

Each run records the plan, binary and shader hashes, per-turn answers, cache hits in tokens, timings and scores in a fresh directory. A completed run returns 1 on any miss. `./scripts/check.sh --m5` uses `--report-only` to log development scores and still fails on worker or harness errors. Offline checks exercise the scorer without inference. These results stay separate from release claims.

### Compare the same conversations across engines

Use the [prepared MLX environment](benchmarks/README.md) and installed Ollama checkpoint. Run the MetalEngine command above first. Set `out` to its parent directory and keep one empty destination per engine.

~~~sh
export MLX_VLM_HOME="${MLX_VLM_HOME:-$HOME/Dev/Tools/mlx-vlm}"
for engine in ollama mlx mlx-q8; do
    "$MLX_VLM_HOME/.venv/bin/python" -B evals/horizon_compare.py "$engine" "$out/$engine" || exit 1
done
~~~

The adapters check the local model files, reuse the MetalEngine message template and use greedy generation with the same 32 or 240 token budgets. Ollama runs on a private loopback port with raw prompts and a 32K context. The runner checks the reported input length on every turn. MLX-VLM runs with its default head and cache in `mlx`. The optional `mlx-q8` profile quantizes the output head to NVFP4 and six global caches to eight bits. This is the benchmark adapter’s configuration. The engines can differ in rounding, masking and cache implementation.

Compare the plan hashes and per-turn scores across directories. Every engine sees its own earlier answers, so a divergence can change subsequent inputs. MLX reuses each conversation’s exact token prefix and starts fresh if re-encoding changes a token. The runner verifies all six global cache lengths after generation. Comparison runs record misses and exit successfully on completion. Use the timing fields only to diagnose individual stalls. No paired speed measurement or holdout claim follows from these scores.

## Live transcription regression

After the release build run `python3 -B evals/multimodal/listen.py`. It feeds all 12 stored WAVs as PCM, checks draft and final-only output against whole-file inference or the digital-silence guard, and requires a draft before EOF on the short speech fixture. It also checks real-time delivery in 20 ms packets, cancellation after a draft, split samples, invalid input and the 20-second limit. The check never opens a microphone. Matching the model on non-speech measures parity only.

See [live latency and name checks](multimodal/listen-latency.md) for the paired control, raw trials, word timing method and synthetic name probe.

## Run from the project root

```sh
swift build -c release
python3 -B evals/test_check.py
out=$(mktemp -d "$HOME/Dump/Scratch/metal-eval.XXXXXXXX")
python3 -B evals/check.py regression evals/regression/documents.json "$out/docs"
python3 -B evals/check.py regression evals/regression/linked-documents.json "$out/linked"
python3 -B evals/check.py regression evals/regression/context.json "$out/context"
```

The eight original document cases include a check that a removed feature returns `UNKNOWN` even when an earlier version names it. The [12 linked-record checks](regression/linked-documents.json) cover conflicting and missing records, type-specific numeric references, swapped times, case, leading zeros and Unicode. The [40 development controls](m5-air/attention/README.md#earlier-grouped-prefill-answer-checks) also vary where the evidence appears. An exit of 1 with a score means one or more answers failed. No score means the evaluation is incomplete. Keep failed and incomplete runs. Never replace their output directories. The context plan builds its own release benchmark, runs one reply per archived prompt and can take several minutes. See [setup and scoring](long-context/README.md). The checkpoint must match the recorded manifest and tokenizer.

For a new suite, invoke `python3 -B evals/check.py development PLAN.json NEW_OUTPUT` or use `holdout` once with a separately prepared, untouched suite. Have the evaluator choose the family before looking at answers. Use the same family for related prompts, seed changes, rewritten versions of the same task, crops, alternate encodings, clips from the same recording or duplicates in different orders. Do not split siblings across development and holdout. Plan paths are relative to the original manifest.

- **Documents** use the [example plan](regression/documents.json). Provide one request per case, with document, question and optional token limit. Expected strings go alongside the request.
- **Text, audio input, images and sampled video** use `"mode": "media-batch"`. Supply 1–4 cases in one batch with the [CLI request fields](../docs/USAGE.md#mixed-requests-and-sampled-video). This example is illustrative and already seen.

```json
{
  "family": "mixed-samples",
  "mode": "media-batch",
  "cases": [
    {"request": {"video": "red-blue.mp4", "prompt": "What color is the background at the beginning of the video? Answer with only the color.", "limit": 12}, "expected": "Red"}
  ]
}
```

- **Long context** uses the [archive plan](regression/context.json) and the existing compressed format, with q8 or f16 KV and the NVFP4 output head. New seeds of the shipped generator still share task templates. The scorer checks fields or exact values, not all factual claims.

Document and batch answers require case-sensitive equality after trimming outer whitespace. Use constrained questions with unambiguous answers. Only request fields reach the model. Report the failed case numbers in input order. Store raw responses, score, original plan, input hashes and runner/build fingerprints together. Keep the source files with the original manifest for replay. Outputs can contain private prompts or excerpts. Keep them local.

## What the guard can check

[seen.jsonl](seen.jsonl) is an append-only local exposure history. Keep it with the project across runs. The historical import includes the archived context prompts, previous document checks, text bursts, speech passages and calibration samples, and selected media fixtures. It is not an exhaustive index of prior experiments. The legacy long-context archive and multimodal release checks are regression only. Historical optimization runs, ad hoc tools and unregistered cases already reviewed are development only.

The runner locks the history and records exposure before inference, even if the process later fails. It rejects a holdout if the family or any recorded input key overlaps. Text keys normalize Unicode, case and whitespace. Documents also register each question and passage independently. Media keys use file bytes so changing the path or spoken-question prompt cannot hide a reused recording. Context checks include the token sequence and rendered user turns. Expected values and output budgets do not establish novelty.

The guard cannot infer paraphrases, shared speakers, re-encoded media or other semantic relationships. Family labels require honest review. Separate checkouts and tools that bypass the runner do not share a lock. Reconcile exposure histories before evaluating elsewhere. Do not use this runner as proof of independent blinding.

## Performance claims

This runner checks quality. It does not score speech synthesis or establish production speed. Keep tuning data separate from confirmation runs. Freeze builds, input families, decoding settings, answer criteria, repeats and stopping rules before comparing. Counterbalance order, match timing boundaries, report warmup and cold runs separately, and retain all outliers. Separate full occupancy from draining batches, output head and KV precision, and first-token time from buffered completion. Report throughput as total output tokens divided by total elapsed time with per-run spread. Count independent source families separately from replays.

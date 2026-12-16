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

# Replaying the M5 Air workloads

The [original report](../README.md) spans multiple builds. [Rebuild its measurements](../repro/README.md#rebuild-the-historical-report) from the recorded inputs, or run the same workloads on the library in this checkout. The [December 14 rerun](../rerun-2026-12-14/) uses the second approach.

The [early experiment tables](observations.md) also record rejected variants and quality failures across builds.

## What survived

[restore.py](restore.py) first reverses [adaptive admission and WAV validation](http-admission.patch), [live transcript verification](live-decode.patch), [incremental audio encoding](streaming-audio.patch), [batched INT8 attention](batch-attention.patch), [SwiGLU prefill fusion](prefill-swiglu.patch), [banded attention](banded-prefill.patch), [prefix cache helper visibility](prefix-cache.patch), [document field selection](document-lookup.patch), [grouped text prefill](long-prefill.patch) and the [M5 prefill schedule](prefill-schedule.patch), then reconstructs the [pre-tuning attention, convolution, projection and TensorOps sources](prefill.patch) in a temporary directory. For the three full library snapshots it also restores the [vision tower and image preprocessing](vision-order.patch) before applying the version-specific patch. The original file hashes verify the result. See the [projection check](../vision/README.md) for the current implementation.

[drivers.json](drivers.json) pins 29 original files by path in history.zip and SHA-256. The files in [drivers](drivers/) retain their original bytes, including old sibling paths. Run measure.py from this checkout. Running a driver directly in its archive directory can fail or write to that directory.

| Original work | Recovered source | How the current rerun uses it |
|---|---|---|
| Round 5 speech | Matched and broader streaming clients, two Swift workers, shader bundle | Original matched driver linked to the current library |
| Round 10 text and media batches | Warm scheduler, Python clients and shader bundle | Same timed code and grouping, current library and media executable |
| Round 17 media | Full share library, shaders and comparison clients | Original clients, current library |
| Round 23 cached decode | Round 20 base plus the integrated runtime patch, shaders and replay driver | Original serial and prepared trial order, current library |
| Partial attention | Full experiment library, batch driver and measurement scripts | Current integrated path only, with the original prompts for each width |
| Four-row endurance | All 11 original shaders are verified during restoration. The endurance client is in the parent directory | Rebuild and run with --four-rows and device counters |

The complete matching Swift library trees for rounds 5 and 10 were unavailable. Retained binaries alone cannot establish their exact source revisions. The original and current head and KV choices differ by workload. Do not substitute the generic media-batch diagnostic for the published scheduler comparison.

[kernels.json](kernels.json) maps 52 shader files across five bundles to their exact bytes. Identical files share one copy. [versions.json](versions.json) pins every Swift and Metal source in three recovered library trees. Restoration maps the nested Swift sources back to their original flat paths by unique filename, applies the patches against the b15102a source contents and verifies the resulting file set and hashes. These are library reconstructions with placeholder executable targets, not complete historic checkouts. Run outside any Git working tree.

~~~sh
h=evals/m5-air/historical
out=$(mktemp -d "$HOME/Dump/Scratch/metal-replay.XXXXXXXX")
for name in media decode partial batch speech sustained; do
  python3 -B "$h/restore.py" "$name" "$out/$name" || exit 1
done
for name in media decode partial; do
  case "$name" in
    media) src=round17/media.swift ;;
    decode) src=round23/integrated/replay.swift ;;
    partial) src=partial/src/Batch.swift ;;
  esac
  swift build --package-path "$out/$name" -c release --target MetalEngine -Xswiftc -enable-testing -j 4 || exit 1
  lib="$out/$name/.build/release"
  swiftc -swift-version 6 -O -I "$lib/Modules" "$h/drivers/$src" "$lib"/MetalEngine.build/*.swift.o \
    -framework ImageIO -framework CoreGraphics -o "$out/$name/client" || exit 1
done
~~~

Batch, speech and sustained restore shader resources only. Restoration never installs the old shaders in the running engine.

## Fresh measurements

Use an isolated copy containing the entire release file set and an empty .build. Use the [pinned model store and private runs.zip](../repro/) and the original machine configuration for comparisons. The archive supplies the Earth and ChartQA inputs. No previous experiment directories are required. The clients use the Swift 6 toolchain (Swift 5 language mode for the original quality client to retain its pre-concurrency global access), Python 3, macOS, Ollama and the installed OpenCode CLI for the agent checks. Keep Python assertions enabled. Use a new private output directory and avoid running other GPU workloads concurrently.

~~~sh
umask 077
h=evals/m5-air/historical
out=$(mktemp -d "$HOME/Dump/Scratch/metal-replay.XXXXXXXX")
data="$HOME/Dev/Data/MetalEngine/m5-air-202612"
M5_COUNTERS=1 zsh evals/m5-air/endurance.zsh "$out/soak" --four-rows
python3 -B "$h/measure.py" "$out/current" prepare --archive "$data/runs.zip"
python3 -B "$h/measure.py" "$out/current" batch media http speech decode cli concurrent widths agent quality long
python3 -B "$h/score.py" "$out/current" "$out/soak" --history "$data/history.zip" > "$out/summary.json"
python3 -B "$h/preserve.py" "$out/current" "$out/soak" "$out/evidence"
python3 -B "$h/score.py" "$out/evidence" "$out/evidence" --history "$data/history.zip" > "$out/rescored.json"
cmp "$out/summary.json" "$out/rescored.json"
~~~

Omit --history and its argument on both scoring commands to skip the optional byte comparison with historical WAVs.

Prepare verifies the archive, selected file hashes, drivers, shader maps and model manifest. It creates a private copy of the drivers, resolves the old relative paths within the new workspace, and builds the Swift clients against this checkout's release objects. It locates Ollama on PATH, honors OLLAMA_MODELS and omits the obsolete pre-optimization arm and its assertion from the staged round 10 comparison. The other arms keep their original timing and alternation. The suite runner checks the executable and source hashes before each suite. Each suite can also run separately once in that workspace.

- **batch** measures two four-request blocks each for equal NVFP4, equal BF16 and unequal BF16 outputs. Prompt encoding and submission are timed. The KV cache is FP32. Both servers start warm. Ollama uses four slots. **widths** uses two processes per width, each with an excluded first trial, then eight or twelve measured batches. Those results check current throughput and token identity separately from the earlier paired optimization study.
- **media** alternates two passes per input. Report complete responses using the external timer. The first-token clocks differ. The score includes all pairs for memory, including failed OCR, and reports correctness separately for the fixed image and invoice subsets. Inspect any changed wording. **concurrent** compares serial and overlapping execution, with an Ollama arm for spoken-image requests only.
- **speech** uses blocks 8 and 9 with matched budgets. Each has an excluded warm-up and twelve passages. Only valid pairs enter the timing comparison. PCM validation cannot rate naturalness. Optional speech-original uses the earlier eight blocks and includes CPU load in four. It is separate from the headline score.
- **decode** compares 24 cached pairs after warm-up. Time gaps are differences between consecutive cumulative timestamps. **long** rebuilds the seven fresh-context cases with prepared decode and INT8 full attention. Check exact IDs and task scores independently. **cli**, **http**, **agent** and **quality** use the existing short prompt, streaming, isolated OpenCode and 26-case grading protocols. The quality score requires every repeat of a case to pass.
- **Preservation** copies the scored inputs, recordings, build metadata, power records and device samples. It excludes local server logs and the temporary OpenCode home. Keep evidence private. The second scoring pass verifies file digests and still needs the pinned tokenizer. Summaries retain timings and the short media answers. No results are read from the older archive to fill missing trials.

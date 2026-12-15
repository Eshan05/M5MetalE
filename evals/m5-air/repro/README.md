# M5 evaluation inputs

## Environment

See the [runner requirements](../../benchmarks/#provision-a-dedicated-runner). Use the [pinned model and tokenizer](../../long-context/manifest.json). The [fixture manifest](fixtures.json) records checksums and identifies the eight media inputs supplied separately in runs.zip. Keep these media and raw outputs outside Git. The [loader](inputs.py) checks the archive and selected media before use.

## Collect a sample

From the repository root, build the release worker and use a new output path. This example runs the media cases with MetalEngine and Ollama.

~~~sh
swift build -c release
out=$(mktemp -d "$HOME/Dump/Scratch/metale-media.XXXXXXXX")
archive="${METALENGINE_ARCHIVE:-$HOME/Dev/Data/MetalEngine/m5-air-202612/runs.zip}"
python3 -B evals/m5-air/repro/collect.py media "$out/images" --archive "$archive" --arms native ollama --blocks 2
~~~

[Case definitions](cases/) specify the inputs, generation limits and expected answers. For cross-engine measurements with artifact checks and regression scoring, use the [benchmark suite](../../benchmarks/).

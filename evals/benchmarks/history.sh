#!/bin/bash
# The caller provides a disposable Swift package outside the Git checkout.
set -euo pipefail
mode=$1
out=$2
a=$PWD/evals/m5-air
h=$a/historical
py=$PWD/.venv-ref/bin/python
export BENCHMARK_WORK="$out/experiments"
mkdir "$BENCHMARK_WORK"
bash evals/benchmarks/prefill.sh "$mode" "$out" "$3"
for scorer in attention ffn profile tile-search second-pass second-pass/batch second-pass/head second-pass/tail second-pass/submit second-pass/resident second-pass/features; do
    python3 -B "$a/$scorer/score.py"
done
python3 -B "$a/second-pass/resident/score_soak.py"
python3 -B "$a/energy/score_energy.py"
python3 -B "$a/second-pass/blocked/score.py" "$a/second-pass/blocked/"{first,second}.csv
python3 -B "$a/second-pass/greens.py"
python3 -B "$a/speculation/score.py" "$a/speculation/trials/"*.jsonl.gz
for script in tile-search/replay second-pass/{replay,greens,batch/replay,blocked/replay,head/replay,tail/replay,submit/replay,resident/replay,features/replay} experiments/replay; do
    bash -n "$a/$script.sh"
done

# Check patch chains against the same layout used by the drivers.
git apply --check "$a/second-pass/tail/last-layer.patch"
git apply --check "$a/second-pass/submit/adapter.patch"
mkdir patch-test
cp -R Sources Package.swift patch-test/
(cd patch-test && git apply "$a/second-pass/submit/adapter.patch" &&
    cp "$a/second-pass/submit/Queue.swift" Sources/MetalEngine/ &&
    git apply --check "$a/second-pass/resident/resident.patch")
for patch in double down final; do
    git apply --check --unidiff-zero "$a/tile-search/$patch.patch"
done
(cd patch-test && git apply --unidiff-zero "$a/tile-search/final.patch" &&
    git apply --check --unidiff-zero "$a/tile-search/select.patch")
(cd patch-test && git apply --reverse "$a/second-pass/features/cache.patch")
cp patch-test/Sources/Runtime/MediaBatch.swift patch-test/main.swift
cp Sources/Runtime/NativeVideo.swift patch-test/
for name in reuse overlap; do
    (cd patch-test && git apply --check --unidiff-zero "$a/experiments/$name.patch")
done
git apply --check -p0 "$a/profile/probe.patch"
git apply --check --unidiff-zero --directory=Sources/MetalEngine "$h/streaming-audio.patch"
if [[ $mode == full ]]; then
    "$py" -B "$a/profile/replay.py" "$out/profile"
    python3 -B "$a/profile/score.py" "$out/profile"
    for script in tile-search/replay second-pass/{replay,greens,batch/replay,blocked/replay,head/replay,tail/replay,submit/replay,resident/replay,features/replay}; do
        bash "$a/$script.sh"
    done
    for trial in 1 2 3 4 5; do
        bash "$a/experiments/replay.sh" "$trial"
    done
fi

# The old verifier expects pre-batch-attention sources. Only change its own copy.
mkdir verifier
cp -R Sources Package.swift verifier/
mkdir -p verifier/evals/m5-air
for dir in profile repro attention experiments; do ln -s "$a/$dir" "verifier/evals/m5-air/$dir"; done
cp -R "$a/speculation" verifier/evals/m5-air/
ln -s "$PWD/evals/long-context" verifier/evals/
ln -s "$PWD/.venv-ref" verifier/
cd verifier
mv Sources/MetalEngine/Models/LFM3/Audio/{AudioStream,TranscriptionStream}.swift .
for rev in live-decode streaming-audio batch-attention; do
    git apply --unidiff-zero --directory=Sources/MetalEngine "$h/$rev.patch"
done
# Trial 6 resolves its inputs relative to the verifier, including during preflight.
local_evals="$PWD/evals/m5-air"
mkdir chain
cp -R Sources "$local_evals/speculation/Verify.swift" chain/
(cd chain && git apply -p0 "$local_evals/speculation/verify.patch" &&
    git apply --unidiff-zero "$local_evals/experiments/compact.patch" &&
    git apply --unidiff-zero "$local_evals/experiments/chain.patch")
if [[ $mode == full ]]; then
    "$py" -B evals/m5-air/speculation/benchmark.py "$out/speculation"
    python3 -B "$a/speculation/score.py" "$out/speculation/"*.jsonl
    bash "$local_evals/experiments/replay.sh" 6
else
    "$py" -B - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, 'evals/m5-air/speculation')
import benchmark
assert len(list(benchmark.additional_cases())) == 5
benchmark.build(Path('compiled').resolve())
PY
fi

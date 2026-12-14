#!/bin/bash
# Run from the checkout root. Run a number from 1 to 6, or all in sequence.
set -euo pipefail
which_trial=${1:-all}
case "$which_trial" in 1|2|3|4|5|6|all) ;; *) echo "Expected 1..6 or all" >&2; exit 2 ;; esac
e="$PWD/evals/m5-air/experiments"
spec="$PWD/evals/m5-air/speculation"
python="$PWD/.venv-ref/bin/python"
work=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/m5-six.XXXXXXXX")
echo "Results in $work"
selected() { [[ "$which_trial" == all || "$which_trial" == "$1" ]]; }
b="$work/build/.build/release"
build() {
  swift build --package-path "$work/build" -c release -j 3 --target MetalEngine -Xswiftc -enable-testing
  cp -R "$b/MetalEngine_MetalEngine.bundle" "$work/"
}
link() {
  swiftc -O -swift-version 6 -I "$b/Modules" "$@" "$b"/MetalEngine.build/*.swift.o \
    -framework ImageIO -framework CoreGraphics
}
if selected 1; then
  swiftc -O "$e/Direct.swift" -o "$work/direct"
  "$work/direct" > "$work/direct.csv"
fi
if [[ "$which_trial" != 1 ]]; then
  mkdir "$work/build"
  cp -R Package.swift Sources "$work/build/"
  if [[ "$which_trial" != 6 ]]; then build; fi
fi
if selected 2; then
  "$python" -B -c 'import json,sys;sys.path.insert(0,"evals/m5-air/attention");from long_prefill import archive;print(json.dumps([c["prefix"]+c["nextTurn"] for c in archive.fixtures()[:2]]))' > "$work/ids.json"
  link "$e/Admission.swift" -o "$work/admit"
  "$work/admit" < "$work/ids.json" > "$work/admission.csv"
fi
if selected 3 || selected 4; then
  sed '/^typealias Request/,$d' evals/multimodal/video.swift > "$work/movies.swift"
  swift "$work/movies.swift" "$work/movies"
  # Reconstruct the pre-cache worker for the two historical patches.
  (cd "$work/build" && git apply --reverse "$e/../second-pass/features/cache.patch")
  for kind in reuse overlap; do
    if [[ "$kind" == reuse ]]; then selected 3 || continue; exe=mediaProbe
    else selected 4 || continue; exe=overlap
    fi
    mkdir "$work/src-$kind"
    cp "$work/build/Sources/Runtime/MediaBatch.swift" "$work/src-$kind/main.swift"
    cp Sources/Runtime/NativeVideo.swift "$work/src-$kind/"
    (cd "$work/src-$kind" && git apply --unidiff-zero "$e/$kind.patch")
    link -package-name build "$work/src-$kind/main.swift" "$work/src-$kind/NativeVideo.swift" -o "$work/$exe"
    python3 -B "$e/media.py" "$work" "$kind" > "$work/$kind.csv"
  done
  if selected 4; then
    swift "$e/LongMovie.swift" "$work/movies/full.mp4" "$work/movies/long.mp4"
    python3 -B "$e/media.py" "$work" overlap --long > "$work/long.csv"
  fi
fi
if selected 5; then
  link "$e/Batch.swift" -o "$work/batch"
  "$work/batch" > "$work/batch.csv"
fi
if selected 6; then
  cp "$spec/Verify.swift" "$work/build/"
  (cd "$work/build" && git apply -p0 "$spec/verify.patch" && git apply --unidiff-zero "$e/compact.patch")
  build
  link "$work/build/Verify.swift" -o "$work/verify"
  "$python" -B -c 'import json,sys;sys.path.insert(0,"evals/m5-air/speculation");import benchmark;print(json.dumps(list(benchmark.inputs())+list(benchmark.additional_cases())))' > "$work/prompts.json"
  "$work/verify" "$work/prompts.json" 1,5,2,6,7,8,9,10 128 6 serial,adaptive,compact > "$work/spec.jsonl"
  python3 -B "$e/summarize.py" "$work/spec.jsonl" > "$work/spec.csv"
  (cd "$work/build" && git apply --unidiff-zero "$e/chain.patch")
  link "$work/build/Verify.swift" -o "$work/chain"
  "$work/chain" "$work/prompts.json" 1,5,2,6 128 4 adaptive,chain > "$work/chain.jsonl"
  python3 -B "$e/summarize.py" "$work/chain.jsonl" > "$work/chain.csv"
fi

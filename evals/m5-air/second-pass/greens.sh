#!/bin/bash
# From the checkout root. No model downloads, checkout edits or runtime flags.
set -euo pipefail
e="$PWD/evals/m5-air/second-pass"
f="$PWD/Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift"
a=Sources/MetalEngine/Models/LFM3/Audio/AudioEncoder.swift
w=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/metal-green-replay.XXXXXXXX")
echo "$w"
mkdir "$w/audio" "$w/build"
(cd evals/long-context && python3 -B - > "$w/ids.json" <<'PYTHON'
import json, run
run.checkpoint_tokenizer_path()
print(json.dumps([r['prefix'] + r['nextTurn'] for r in run.fixtures()]))
PYTHON
)
cp -R Package.swift Sources "$w/build/"
# Restore the pre-integration encoder for the original prototype comparison.
(cd "$w/build" && git apply --directory=Sources/MetalEngine --unidiff-zero "$e/../historical/streaming-audio.patch" &&
  mv "${a%/*}/AudioStream.swift" "${a%/*}/TranscriptionStream.swift" "$w/")
build_engine() {
  # Never link the patched encoder with objects from the control build.
  b="$w/$1/release"
  # One LLVM codegen partition keeps the reference and patched builds
  # comparable under Swift 6.3.3. This does not change runtime thread count.
  swift build --package-path "$w/build" --scratch-path "$w/$1" -c release --target MetalEngine -Xswiftc -enable-testing -Xswiftc -num-threads -Xswiftc 1 -j 3
  cp -R "$b/MetalEngine_MetalEngine.bundle" "$w/"
}
link_probe() {
  swiftc -O -swift-version 6 -I "$b/Modules" "$1" "$b"/MetalEngine.build/*.swift.o \
    -framework ImageIO -framework CoreGraphics -o "$w/$2"
}
build_engine control
swiftc -O "$e/Cooperative.swift" -o "$w/coop"
"$w/coop" > "$w/cooperative.txt"
python3 -B "$e/cooperative.py" "$w"
link_probe "$w/Direct.swift" direct
"$w/direct" "$f" "$w/Candidate.swift" > "$w/direct.csv"
for name in Head Gather; do
  cat "$e/HeadSetup.swift" "$e/$name.swift" > "$w/main.swift"
  link_probe "$w/main.swift" "$name"
  "$w/$name" < "$w/ids.json" > "$w/$(echo "$name" | tr A-Z a-z).csv"
done
link_probe "$e/audio/Oracle.swift" oracle
"$w/oracle" evals/m5-air/repro/fixtures/*.wav > "$w/audio/oracle.txt"
cmp "$e/audio/oracle.txt" "$w/audio/oracle.txt"
(cd "$w/build" && git apply "$e/audio/history.patch" && cat "$e/audio/Stream.swift" >> "$a")
build_engine patched
link_probe "$e/audio/Check.swift" audio-check
"$w/audio-check" "$w/audio/oracle.txt" > "$w/audio/parity.csv"
"$w/audio-check" "$w/audio/oracle.txt" --time > "$w/audio/times.csv"
python3 -B "$e/greens.py" "$w"

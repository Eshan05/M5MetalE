#!/bin/bash
# Run from the repo root on an M5. Keep the source, workers and artifacts separate.
set -euo pipefail
e="$PWD/evals/m5-air/second-pass"
work=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/metal-yellow.XXXXXXXX")
echo "Output directory $work"
mkdir "$work/build"
cp -R Package.swift Sources "$work/build/"
swift build --package-path "$work/build" -c release --target MetalEngine -j 3 -Xswiftc -enable-testing
b="$work/build/.build/release"
cp -R "$b/MetalEngine_MetalEngine.bundle" "$work/"
swiftc -O "$e/Lanes.swift" -o "$work/lanes"
for driver in KV Overlap; do
  swiftc -O -swift-version 6 -I "$b/Modules" "$e/$driver.swift" "$b"/MetalEngine.build/*.swift.o \
    -framework ImageIO -framework CoreGraphics -o "$work/$driver"
done
"$work/lanes" > "$work/lanes-a.csv"
"$work/lanes" --second > "$work/lanes-b.csv"
.venv-ref/bin/python -B "$e/kv.py" "$work/KV" > "$work/kv.csv"
"$work/Overlap" > "$work/overlap-a.csv"
"$work/Overlap" --reverse > "$work/overlap-b.csv"
python3 -B "$e/score.py" "$work"

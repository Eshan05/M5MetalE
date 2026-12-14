#!/bin/bash
# Run from checkout root with the local LFM3 Omni checkpoint.
set -euo pipefail
e="$PWD/evals/m5-air/second-pass/head"
w=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/metale-head.XXXXXXXX")
echo "$w"
cp -R Sources Package.swift "$w/"
gzip -dc evals/long-context/cases.json.gz > "$w/ids.json"
cd "$w"
swift build -c release --target MetalEngine -Xswiftc -enable-testing -j 3
b=.build/release
cp -R "$b/MetalEngine_MetalEngine.bundle" .
swiftc -O -swift-version 6 -I "$b/Modules" "$e/Head.swift" "$b"/MetalEngine.build/*.swift.o \
  -framework ImageIO -framework CoreGraphics -o head-test
./head-test "$e/winner.metal" ids.json > head.csv
python3 -B "$e/score.py" head.csv

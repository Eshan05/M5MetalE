#!/bin/bash
# Apply only to the disposable package. No service or model download required.
set -euo pipefail
e="$PWD/evals/m5-air/second-pass/tail"
w=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/metale-tail.XXXXXXXX")
echo "$w"
cp -R Sources Package.swift "$w/"
gzip -dc evals/long-context/cases.json.gz > "$w/ids.json"
cd "$w"
git apply "$e/last-layer.patch"
swift build -c release --target MetalEngine -Xswiftc -enable-testing -j 3
b=.build/release
cp -R "$b/MetalEngine_MetalEngine.bundle" .
swiftc -O -swift-version 6 -I "$b/Modules" "$e/Tail.swift" "$b"/MetalEngine.build/*.swift.o \
  -framework ImageIO -framework CoreGraphics -o tail-test
./tail-test < ids.json > tail.csv
python3 -B "$e/score.py" tail.csv

#!/bin/bash
# Run at the checkout root with Swift 6.3, macOS 26 and the local checkpoint.
set -euo pipefail
e="$PWD/evals/m5-air/second-pass/submit"
w=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/metale-submit.XXXXXXXX")
echo "$w"
cp -R Sources Package.swift "$w/"
gzip -dc evals/long-context/cases.json.gz > "$w/fixtures.json"
cd "$w"
git apply "$e/adapter.patch"
cp "$e/Queue.swift" Sources/MetalEngine/
swift build -c release --target MetalEngine -Xswiftc -enable-testing -j 3
b=.build/release
cp -R "$b/MetalEngine_MetalEngine.bundle" .
swiftc -O -target arm64-apple-macosx26.0 -swift-version 6 -I "$b/Modules" "$e/Measure.swift" \
    "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o measure
./measure < fixtures.json > submit.csv
python3 -B "$e/score.py" submit.csv

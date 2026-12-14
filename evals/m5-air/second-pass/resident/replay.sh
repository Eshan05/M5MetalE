#!/bin/bash
# Run at the checkout root with Swift 6.3, macOS 26 and the local checkpoint.
set -euo pipefail
e="$PWD/evals/m5-air/second-pass/resident"
s="$e/../submit"
w=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/metale-resident.XXXXXXXX")
echo "$w"
cp -R Sources Package.swift "$w/"
gzip -dc evals/long-context/cases.json.gz > "$w/fixtures.json"
cd "$w"
git apply "$s/adapter.patch"
cp "$s/Queue.swift" Sources/MetalEngine/
git apply "$e/resident.patch"
cat "$e/Resident.swift" >> Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift
swift build -c release --target MetalEngine -Xswiftc -enable-testing -j 3
b=.build/release
cp -R "$b/MetalEngine_MetalEngine.bundle" .
swiftc -O -target arm64-apple-macosx26.0 -swift-version 6 -I "$b/Modules" "$e/Measure.swift" \
    "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o measure
swiftc -O -target arm64-apple-macosx26.0 -swift-version 6 -I "$b/Modules" "$e/Soak.swift" \
    "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o soak
./measure --boundaries < fixtures.json > boundaries.csv
./measure < fixtures.json > resident.csv
python3 -B "$e/score.py" resident.csv
python3 -B "$e/soak.py"
python3 -B "$e/score_soak.py" soak.csv.gz

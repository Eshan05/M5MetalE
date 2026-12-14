#!/bin/bash
# Run at the checkout root. Only the temporary build has comparison switches.
set -euo pipefail
e="$PWD/evals/m5-air/second-pass/batch"
w=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/metal-batch-replay.XXXXXXXX")
echo "Replay directory $w"
mkdir "$w/build"
cp -R Package.swift Sources "$w/build/"
python3 -B - "$w/build/Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift" > "$w/ids.json" <<'PY'
import gzip, hashlib, json, sys
from pathlib import Path

p = Path(sys.argv[1])
text = p.read_text()
for anchor, replacement in [
    ("    public private(set) var lastGPUSeconds",
     '    var experiment = false\n    let fullOnly = CommandLine.arguments.contains("--full-only")\n    public private(set) var lastGPUSeconds'),
    ("private func attentionGrid(_ sessions: [LFM3Session]) throws -> AttentionGrid? {",
     "private func attentionGrid(_ sessions: [LFM3Session]) throws -> AttentionGrid? {\n        if !experiment { return nil }"),
    ("(!sliding || grid.fullWindows)", "(!sliding || (!fullOnly && grid.fullWindows))"),
]:
    assert text.count(anchor) == 1, anchor
    text = text.replace(anchor, replacement)
p.write_text(text)
archive = Path("evals/long-context")
data = gzip.decompress((archive / "cases.json.gz").read_bytes())
assert hashlib.sha256(data).hexdigest() == json.loads((archive / "manifest.json").read_text())["fixtureSHA256"]
print(json.dumps([x["prefix"] + x["nextTurn"] for x in json.loads(data)[:4]]))
PY
swift build --package-path "$w/build" -c release --target MetalEngine -j 3 -Xswiftc -enable-testing
b="$w/build/.build/release"
cp -R "$b/MetalEngine_MetalEngine.bundle" "$w/"
for driver in Benchmark Burst; do
  swiftc -O -swift-version 6 -I "$b/Modules" "$e/$driver.swift" "$b"/MetalEngine.build/*.swift.o \
    -framework ImageIO -framework CoreGraphics -o "$w/$driver"
done
cd "$w"
./Benchmark 8 48 0 1 2 3 4 5 --full-only < ids.json > full.jsonl
./Benchmark 8 48 2 3 5 4 1 0 < ids.json > combo.jsonl
./Burst 8 < ids.json > burst.jsonl
./Benchmark 12 64 1 < ids.json > repeat.jsonl
./Benchmark 8 128 6 < ids.json > long.jsonl
python3 -B "$e/score.py" "$w"

#!/bin/bash
# Run inside the isolated source snapshot. Plan mode compiles but never times probes.
set -euo pipefail
mode=$1
out=$2
a="$PWD/evals/m5-air"
b="${METAL_TEST_LIB:?missing diagnostic library}"
p="$out/probes"
mkdir "$p"
cp -R "$b/MetalEngine_MetalEngine.bundle" "$p/"
for probe in vision/CheckBands vision/CheckFFN attention/CheckPrefill ffn/CheckSwiGLU; do
    swiftc -O "$a/$probe.swift" -o "$p/${probe##*/}"
done
swiftc -O -whole-module-optimization -swift-version 6 -package-name MetalEngine \
    Sources/MetalEngine/Models/LFM3/Vision/VisionImage.swift "$a/sweep/CheckImage.swift" -o "$p/CheckImage"
pkg=$(basename "$PWD" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9_]/_/g')
for probe in attention/CheckGrouped attention/CheckTail ffn/CheckResidual energy/verify_unpack \
             ../opencode/CheckPrefixes ../long-context/verify_documents ../long-context/verify_tokenizer; do
    swiftc -O -swift-version 6 -package-name "$pkg" -I "$b/Modules" "$a/$probe.swift" \
        "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$p/${probe##*/}"
done
if [[ $mode == full ]]; then
    "$p/CheckBands" Sources/MetalEngine/Models/LFM3/Vision/VisionGPU.swift > "$p/bands.log"
    "$p/CheckPrefill" Sources/MetalEngine > "$p/prefill.log"
    gzip -dc evals/long-context/cases.json.gz | "$p/verify_tokenizer"
    for exe in CheckPrefixes verify_documents verify_unpack CheckGrouped CheckTail CheckResidual CheckImage CheckSwiGLU CheckFFN; do
        "$p/$exe" > "$p/$exe.log"
    done
fi

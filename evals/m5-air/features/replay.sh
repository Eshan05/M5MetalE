#!/bin/bash
# Time the shipping worker. Instrument a separate copy only for state checks.
set -euo pipefail
e="$PWD/evals/m5-air/features"
w="${BENCHMARK_WORK:?set BENCHMARK_WORK to a private directory}/visual-cache"
mkdir "$w"
echo "$w"
swiftc -swift-version 6 -O Sources/Runtime/VisualCache.swift "$e/CacheChecks.swift" -o "$w/cacheChecks"
"$w/cacheChecks"
mkdir "$w/build"
cp -R Sources Package.swift "$w/build/"
runtime="$w/build/Sources/Runtime"
build() { swift build --package-path "$w/build" -c release -j 3 --product lfm3-check; }
sed '/^typealias Request/,$d' evals/multimodal/video.swift > "$w/movies.swift"
swift "$w/movies.swift" "$w/movies"
swift "$e/Fixtures.swift" "$w/movies" "$PWD/evals/m5-air/repro/fixtures/negation.wav"
python3 -B "$e/probe.py" "$w"

# Capture full prompt and media digests outside the timed runs.
python3 -B "$e/audit.py" "$runtime/MediaBatch.swift"
build
METAL_CACHE_WORKER="$w/build/.build/release/lfm3-check" python3 -B "$e/check.py" "$w"
python3 -B "$e/score.py" "$w"

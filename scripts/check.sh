#!/bin/bash
# Run the same offline checks locally and on GitHub. Only --m5 loads weights.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --m5 ) ]]; then
    echo "Usage: $0 [--m5]" >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
swift --version
python3 --version
if [[ -n ${METAL_CANDIDATE:-} ]]; then
    # Build the library and the independent diagnostic tool, never the CLI.
    swift build -c release -j 3 --product metal-engine
else
    swift build -c release -j 3
fi
bin=$(swift build -c release --show-bin-path)
if [[ -n ${METAL_CANDIDATE:-} ]]; then
    python3 -B evals/benchmarks/candidate.py "$METAL_CANDIDATE" "$bin/lfm3-check"
fi
if [[ -n ${METAL_RELEASE_MANIFEST:-} ]]; then
    python3 -B evals/benchmarks/artifacts.py "$bin" "$METAL_RELEASE_MANIFEST"
fi
for exe in lfm3-check metal-engine; do
    test -x "$bin/$exe"
    lipo "$bin/$exe" -verify_arch arm64
done
python3 -m unittest discover -s evals -p 'test_*.py'
python3 -m unittest discover -s evals/benchmarks -p "test_*.py"
python3 -B evals/m5-air/charts.py --check
python3 -B evals/benchmarks/published.py
python3 evals/opencode/verify.py Protocol CLI.test_conflicting_layouts

# Keep @testable imports out of the release build. SwiftPM and Swift Build
# emit either per-file objects or one library object.
swift build -c debug --target MetalEngine -j 3
debug=$(swift build -c debug --show-bin-path)
modules="$debug/Modules"
objects=("$debug"/MetalEngine.build/*.swift.o)
if [[ -f "$debug/MetalEngine.o" ]]; then
    modules="$debug"
    objects=("$debug/MetalEngine.o")
fi
tmp=$(mktemp -d "$PWD/.build/check.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
swiftc -swift-version 6 -O Sources/Runtime/VisualCache.swift \
    evals/m5-air/features/CacheChecks.swift -o "$tmp/visual-cache"
"$tmp/visual-cache"
for source in evals/long-context/verify_documents.swift evals/multimodal/verify.swift; do
    swiftc -swift-version 6 -D OFFLINE -I "$modules" "$source" "${objects[@]}" \
        -framework ImageIO -framework CoreGraphics -o "$tmp/verify"
    "$tmp/verify"
done

# Package an allowlist. Both the Python launcher and SwiftPM use relative paths.
archive=MetalEngine-macos-arm64.tar.gz
bundle=MetalEngine_MetalEngine.bundle
stage="$tmp/MetalEngine"
mkdir -p "$stage/agent" "$stage/.build/release" "$tmp/unpacked"
cp metal LICENSE "$stage/"
cp agent/{embeddings,serve,protocol,batching,native,generate,responses,codex_local,setup_local}.py "$stage/agent/"
cp -R "$bin/lfm3-check" "$bin/$bundle" "$stage/.build/release/"
(
    cd "$tmp"
    if [[ -n ${METAL_CANDIDATE:-} ]]; then
        cp "$METAL_CANDIDATE" "$archive"
    else
        COPYFILE_DISABLE=1 tar -czf "$archive" MetalEngine
    fi
    shasum -a 256 "$archive" > "$archive.sha256"
    shasum -a 256 -c "$archive.sha256"
    tar -xzf "$archive" -C unpacked
)
python3 -B evals/benchmarks/candidate.py "$tmp/$archive" "$tmp/checked-worker"
cmp "$bin/lfm3-check" "$tmp/checked-worker"
cli="$tmp/unpacked/MetalEngine"
worker="$cli/.build/release/lfm3-check"
resources="$cli/.build/release/$bundle"
if [[ -d "$resources/Contents/Resources" ]]; then resources="$resources/Contents/Resources"; fi
diff -r Sources/MetalEngine/Shaders "$resources/Shaders"
cmp "$bin/lfm3-check" "$worker"
codesign --verify --strict "$worker"
otool -P "$worker" | grep 'NSMicrophoneUsageDescription'
"$cli/metal" --help >/dev/null
"$cli/metal" listen --help >/dev/null
"$cli/metal" embed --help >/dev/null
# Exercise packaged imports under an isolated home. Never activate a login job.
HOME="$tmp/setup home" "$cli/metal" setup-agents >/dev/null
service="$tmp/setup home/Library/Application Support/MetalEngine/OpenCode"
plutil -lint "$service/local.metalengine.opencode.plist"
python3 -EsB "$service/MetalEngine/agent/serve.py" --help >/dev/null
status=0
"$worker" 2>"$tmp/usage" || status=$?
[[ $status == 2 ]] || exit 1
grep '^usage: lfm3-check' "$tmp/usage"

if [[ ${1:-} == --m5 ]]; then
    [[ $(sysctl -n machdep.cpu.brand_string) == "Apple M5"* ]] || {
        echo "The --m5 checks require an M5 Mac." >&2
        exit 1
    }
    "$bin/metal-engine"
    "$cli/metal" bench --runs 2 --max-tokens 16
    python3 -B evals/m5-air/http/verify.py "$cli/metal" | tee .build/http-queue.jsonl
    python3 evals/opencode/verify.py CLI OpenCodeImages PrefixRetention.test_long_prompt_branches
    python3 -B evals/media_prefix.py
    python3 evals/multimodal/listen.py
    horizon=$(mktemp -d "$PWD/.build/horizon.XXXXXXXX")
    python3 -B evals/horizon.py "$horizon/results" --worker "$worker" --report-only
    echo "Development conversation results in $horizon/results"
    swift evals/multimodal/video.swift "$tmp/video"
    python3 -B evals/m5-air/http/history.py "$cli/metal" "$tmp/video/full.mp4"
    cp "$tmp/video/accuracy.json" .build/video-accuracy.json
fi

mkdir -p .build/dist
mv "$tmp/$archive" "$tmp/$archive.sha256" .build/dist/
echo "Verified .build/dist/$archive"

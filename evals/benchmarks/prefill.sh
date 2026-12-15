#!/bin/bash
# Build each distinct historical arm once, keeping shader bundles with its clients.
set -euo pipefail
mode=$1
work="$2/experiments/prefill"
docs=$3
a="$PWD/evals/m5-air/attention"
h="$PWD/evals/m5-air/historical"
py="$PWD/.venv-ref/bin/python"
mkdir -p "$work"
for variant in current unfused unbanded ungrouped schedule; do
    root="$work/$variant"
    mkdir "$root"
    cp -R Package.swift Sources "$root/"
    patches=()
    case "$variant" in
        unfused) patches=(prefill-swiglu) ;;
        unbanded) patches=(prefill-swiglu banded-prefill) ;;
        ungrouped) patches=(prefill-swiglu banded-prefill long-prefill) ;;
        schedule) patches=(prefill-swiglu prefill-schedule) ;;
    esac
    for patch in ${patches[@]+"${patches[@]}"}; do
        (cd "$root/Sources/MetalEngine" && git apply --unidiff-zero "$h/$patch.patch")
    done
    if [[ "$mode" == plan && "$variant" != current ]]; then continue; fi
    if [[ "$variant" == current ]]; then
        b="${METAL_TEST_LIB:?missing diagnostic library}"
    else
        swift build --package-path "$root" -c release -j 3 -Xswiftc -enable-testing --product lfm3-check
        b="$root/.build/release"
    fi
    cp -R "$b/MetalEngine_MetalEngine.bundle" "$root/"
    for pair in "$a/ChunkPairs.swift:chunks" "$a/LongPrefill.swift:measure" "evals/long-context/benchmark.swift:quality"; do
        swiftc -O -swift-version 6 -package-name metal_engine -I "$b/Modules" "${pair%:*}" \
            "$b"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$root/${pair##*:}"
    done
done
if [[ "$mode" == plan ]]; then exit 0; fi
python3 -B "$a/prefill.py" "$work/schedule/.build/release/lfm3-check" \
    "$work/unfused/.build/release/lfm3-check" > "$work/schedule.csv"
for pair in ungrouped:unbanded unbanded:unfused unfused:current; do
    path="$work/pair-${pair%:*}"
    mkdir "$path"
    ln -s "$work/${pair%:*}" "$path/ref"
    ln -s "$work/${pair##*:}" "$path/after"
    for check in speed chunks boundaries; do
        "$py" -B "$a/long_prefill.py" "$path" "$check"
    done
    if [[ "$pair" == unbanded:unfused ]]; then
        ln -s "$docs" "$path/doc-check"
        "$py" -B "$a/long_prefill.py" "$path" quality
        "$py" -B "$a/long_prefill.py" "$path" summary
    fi
done

#!/bin/bash
# Run from checkout root with the local LFM3 Omni checkpoint and evaluation venv.
set -euo pipefail
e="$PWD/evals/m5-air/tile-search"
work=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/m5-tile-search.XXXXXXXX")
echo "Results in $work"
p=Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift
copy_arm() {
    mkdir "$work/$1"
    cp -R Package.swift Sources "$work/$1/"
}
apply_trial() {
    (cd "$work/$1" && git apply --unidiff-zero "$e/$2.patch")
}
copy_arm ref
copy_arm double
apply_trial double double
copy_arm after
apply_trial after down
copy_arm select
apply_trial select final
apply_trial select select
copy_arm final
apply_trial final final

link_probe() {
    swiftc -O -swift-version 6 -I "$b/Modules" "$1" "$b"/MetalEngine.build/*.swift.o \
        -framework ImageIO -framework CoreGraphics -o "$2"
}
for arm in ref after select final; do
    swift build --package-path "$work/$arm" -c release -j 3 --target MetalEngine -Xswiftc -enable-testing
    b="$work/$arm/.build/release"
    cp -R "$b/MetalEngine_MetalEngine.bundle" "$work/$arm/"
    link_probe evals/m5-air/attention/ChunkPairs.swift "$work/$arm/chunks"
    if [[ $arm == ref ]]; then
        cp -R "$b/MetalEngine_MetalEngine.bundle" "$work/"
        link_probe "$e/Search.swift" "$work/search"
    fi
done
search() {
    "$work/search" "$work/ref/$p" "$work/double/$p" "$@"
}
search > "$work/initial.csv"
search --extended > "$work/extended.csv"
search --tails > "$work/tails.csv"
.venv-ref/bin/python -B "$e/paired.py" "$work" after > "$work/paired.csv"
for arm in select final; do
    .venv-ref/bin/python -B "$e/paired.py" "$work" "$arm" > "$work/$arm.csv"
done
mkdir "$work/session"
ln -s "$work/ref" "$work/session/ref"
ln -s "$work/final" "$work/session/after"
.venv-ref/bin/python -B evals/m5-air/attention/long_prefill.py "$work/session" boundaries
cp "$work/session/boundaries.csv" "$work/"
python3 -B "$e/score.py" "$work"

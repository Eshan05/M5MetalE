#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
w=$(mktemp -d "${BENCHMARK_WORK:-$HOME/Dump/Scratch}/metal-blocks.XXXXXXXX")
echo "$w"
(cd "$d/../../../long-context" && python3 -B -c 'import run; run.checkpoint_tokenizer_path()')
cd "$w"
python3 -B "$d/variants.py"
swiftc -O "$d/test.swift" -o probe
./probe > first.csv
./probe --second > second.csv
python3 -B "$d/score.py" first.csv second.csv
python3 -B "$d/entropy.py" > entropy.txt
cat entropy.txt
cmp "$d/per-matrix.json" per-matrix.json

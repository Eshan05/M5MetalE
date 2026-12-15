#!/bin/zsh
# Keep the output path new. The archived fixture, Swift sources and measured rows
# are independent of any development-only model files outside the local store.
set -eu
root=${0:A:h:h:h}
if (( $# != 1 )) && [[ $# != 2 || ${2:-} != --four-rows ]]; then
    echo "usage: zsh evals/m5-air/endurance.zsh NEW_DIR [--four-rows]" >&2
    exit 2
fi
out=${1:A}
shift
mkdir "$out"
cd "$root"
python3 -B - "$out" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "evals/long-context")
import run
run.tokenizer()
case, = (c for c in run.fixtures() if c['name'] == 'fiction-analysis')
(Path(sys.argv[1]) / 'cases.json').write_text(json.dumps([case]))
PY
release=${METAL_TEST_LIB:-"$out/build/release"}
if [[ -z ${METAL_TEST_LIB:-} ]]; then
    swift build -c release -j 4 -Xswiftc -enable-testing --target MetalEngine --scratch-path "$out/build"
fi
cp -R "$release/MetalEngine_MetalEngine.bundle" "$out/"
swiftc -swift-version 6 -O -I "$release/Modules" evals/m5-air/endurance.swift \
  "$release"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/sustained"
cd "$out"
date
pmset -g batt
pmset -g | awk '/powermode/'
if [[ ${M5_COUNTERS:-0} == 1 ]]; then
    python3 -B "$root/evals/m5-air/repro/counters.py" "$@"
else
    ./sustained 900 soak.jsonl "$@"
fi
date
pmset -g batt

#!/bin/zsh
set -eu
cd "${0:A:h}/../.."
out=${1:?pass a new output directory}
if [[ ! -x .venv-ref/bin/python ]]; then
    echo "Set up .venv-ref first. See evals/m5-air/repro/README.md" >&2
    exit 1
fi
mkdir "$out"
if [[ -z ${METAL_TEST_LIB:-} ]]; then
    swift build -c release -j 3 --product lfm3-check
    swift build -c release -j 3 -Xswiftc -enable-testing --target MetalEngine --scratch-path "$out/testing"
fi
r=${METAL_TEST_LIB:-"$out/testing/release"}
cp -R "$r/MetalEngine_MetalEngine.bundle" "$out/"
swiftc -swift-version 6 -O -I "$r/Modules" evals/multimodal/verify.swift "$r"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/verify"
.venv-ref/bin/python - "$out" <<'PY'
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
path = Path(sys.argv[1])
sys.path.insert(0,'evals/reference')
import vision_reference as vision
pixels = np.random.default_rng(0).standard_normal((64,1536)).astype(np.float32)
pixels.tofile(path/'pixels.bin')
np.asarray(vision.forward(mx.array(pixels))).tofile(path/'projected.bin')
PY
"$out/verify" "$out"
.build/release/lfm3-check --speak "The quick brown fox jumps over the lazy dog." "$out/speech.wav" 42
.build/release/lfm3-check --speak-gpu "The quick brown fox jumps over the lazy dog." "$out/speech-gpu.wav" 42
# A seeded long read that previously looped on its last instruction for
# over 38 seconds. This bounds duration only. Check the transcript separately.
passage="Before you start the recording, close the windows and move the microphone away from the fan. Read the first sentence slowly, pause, and listen to it through your headphones. Can you hear the clock in the next room? If you can, move closer to the microphone and try again. When the sound is clear, save the file and send a copy to the editor."
.build/release/lfm3-check --speak-gpu "$passage" "$out/passage.wav" 413 --sentence-groups
.venv-ref/bin/python - "$out/speech.wav" "$out/speech-gpu.wav" "$out/passage.wav" <<'PY'
import wave,sys,numpy as np
for recording in sys.argv[1:]:
    with wave.open(recording) as w:
        assert (w.getframerate(),w.getsampwidth(),w.getnchannels())==(24000,2,1)
        a=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(float)
        assert len(a)%1920==0 and np.sqrt(np.mean(a*a))>10 and np.max(np.abs(a))<32767
        if recording.endswith('/passage.wav'):
            assert 15 < len(a)/24000 < 32, "long speech ended early or ran on"
PY

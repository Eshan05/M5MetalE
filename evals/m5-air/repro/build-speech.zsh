#!/bin/zsh
set -eu
cd "${0:A:h}/../../.."
swift build -c release -j 4
release=$(swift build -c release --show-bin-path)
swiftc -swift-version 6 -O -I "$release/Modules" evals/m5-air/repro/speech.swift \
    "$release"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics \
    -o "$release/speech-probe"

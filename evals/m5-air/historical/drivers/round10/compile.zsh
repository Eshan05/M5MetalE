set -e
r=../metal-engine/.build/release
mkdir -p joined
cp -R "$r/MetalEngine_MetalEngine.bundle" joined/
for n in "$@"; do swiftc -swift-version 6 -O -I "$r/Modules" "$n.swift" $r/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "joined/$n"; done

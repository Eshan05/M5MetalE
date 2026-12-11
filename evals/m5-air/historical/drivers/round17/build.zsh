set -eu
a=$1
src=$a
(cd "$src"; swift build -c release -Xswiftc -enable-testing --target MetalEngine) > "$a/build.log" 2>&1
r="$src/.build/release"
cp -R "$r/MetalEngine_MetalEngine.bundle" "$a/"
shift
for n in "$@"; do swiftc -swift-version 6 -O -I "$r/Modules" "$n.swift" $r/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$a/$n" >> "$a/build.log" 2>&1; done

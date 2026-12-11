// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MetalEngine",
    platforms: [.macOS(.v15)],
    targets: [
        .target(
            name: "MetalEngine",
            resources: [.copy("Shaders")],
            linkerSettings: [.linkedFramework("ImageIO"), .linkedFramework("CoreGraphics")]
        ),
        .executableTarget(
            name: "metal-engine",
            dependencies: ["MetalEngine"],
            path: "Sources/Benchmarks"
        ),
        .executableTarget(
            name: "lfm3-check",
            dependencies: ["MetalEngine"],
            path: "Sources/Runtime"
        ),
    ]
)

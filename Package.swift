// swift-tools-version: 6.0
import PackageDescription
import Foundation

let microphonePlist = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("Sources/Runtime/Microphone.plist").path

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
            path: "Sources/Runtime",
            exclude: ["Microphone.plist"],
            linkerSettings: [.unsafeFlags([
                "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist",
                "-Xlinker", microphonePlist
            ])]
        ),
    ]
)

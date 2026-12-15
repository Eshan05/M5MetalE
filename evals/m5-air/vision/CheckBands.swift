// Check the full vision projection against independent 32-row calls to the release kernel.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!

func projection(_ file: String) throws -> MTLComputePipelineState {
    let text = try String(contentsOfFile: file, encoding: .utf8)
    let marker = "private static let mppSource = \"\"\""
    guard let start = text.range(of: marker)?.upperBound,
          let end = text[start...].range(of: "\"\"\"")?.lowerBound else {
        fatalError("Missing vision MPP source in \(file)")
    }
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = try device.makeLibrary(source: String(text[start..<end]), options: options)
    return try device.makeComputePipelineState(function: library.makeFunction(name: "proj")!)
}

func input(_ count: Int, seed: UInt32) -> MTLBuffer {
    let buffer = device.makeBuffer(length: count * 2, options: .storageModeShared)!
    let ptr = buffer.contents().assumingMemoryBound(to: UInt16.self)
    var state = seed
    for i in 0..<count {
        state = state &* 1664525 &+ 1013904223
        // Signed, finite BF16. Use different values even for adjacent tiles.
        ptr[i] = UInt16((state >> 16) & 0x83ff) | 0x3c00
    }
    return buffer
}

let projectionKernel = try projection(CommandLine.arguments[1])
let shapes = [(32, 1024, 64), (992, 1024, 512), (1024, 1024, 2560),
              (1056, 1024, 3072), (2016, 4096, 2048), (2048, 4096, 4096),
              (2080, 1536, 1024), (4096, 2560, 1024), (8160, 1024, 2560),
              (8160, 2560, 1024), (8192, 1024, 1024)]
for (m, k, n) in shapes {
    try autoreleasepool {
        let a = input(m * k, seed: 71)
        let b = input(n * k, seed: 313)
        func project(_ chunk: Int, _ sentinel: Int32) throws -> MTLBuffer {
            let out = device.makeBuffer(length: m * n * 4, options: .storageModeShared)!
            memset(out.contents(), sentinel, out.length)
            let command = queue.makeCommandBuffer()!
            let encoder = command.makeComputeCommandEncoder()!
            encoder.setComputePipelineState(projectionKernel)
            encoder.setBuffer(b, offset: 0, index: 1)
            for (slot, value) in [k, n, chunk / 32].enumerated() {
                var scalar = UInt32(value)
                encoder.setBytes(&scalar, length: 4, index: slot + 3)
            }
            for row in stride(from: 0, to: m, by: chunk) {
                encoder.setBuffer(a, offset: row * k * 2, index: 0)
                encoder.setBuffer(out, offset: row * n * 4, index: 2)
                encoder.dispatchThreadgroups(.init(width: (chunk / 32) * (n / 64), height: 1, depth: 1),
                                             threadsPerThreadgroup: .init(width: 32, height: 1, depth: 1))
            }
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            return out
        }
        let tiled = try project(32, 0xff)
        let full = try project(m, 0x55)
        precondition(memcmp(tiled.contents(), full.contents(), full.length) == 0,
                     "Projection mismatch at \(m) × \(k) × \(n)")
    }
}
print("Checked \(shapes.count) vision projection shapes")

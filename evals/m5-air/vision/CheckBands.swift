// Compare the actual embedded projection kernels without a model or tokenizer.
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

let paths = CommandLine.arguments.dropFirst()
precondition(paths.count == 2, "Expected reference and current VisionGPU.swift")
let kernels = try paths.map(projection)
let shapes = [(32, 1024, 64), (992, 1024, 512), (1024, 1024, 2560),
              (1056, 1024, 3072), (2016, 4096, 2048), (2048, 4096, 4096),
              (2080, 1536, 1024), (4096, 2560, 1024), (8160, 1024, 2560),
              (8160, 2560, 1024), (8192, 1024, 1024)]
print("rows,k,n,round,original_ms,banded_ms")
for (m, k, n) in shapes {
    try autoreleasepool {
        let a = input(m * k, seed: 71)
        let b = input(n * k, seed: 313)
        let outputs = kernels.map { _ in device.makeBuffer(length: m * n * 4, options: .storageModeShared)! }
        for round in 0...6 {
            var ms = [0.0, 0.0]
            for index in round.isMultiple(of: 2) ? [0, 1] : [1, 0] {
                let out = outputs[index]
                // Different sentinels expose tiles missed by either implementation.
                if round == 0 { memset(out.contents(), index == 0 ? 0xff : 0x55, out.length) }
                let command = queue.makeCommandBuffer()!
                let encoder = command.makeComputeCommandEncoder()!
                encoder.setComputePipelineState(kernels[index])
                for (slot, buffer) in [a, b, out].enumerated() {
                    encoder.setBuffer(buffer, offset: 0, index: slot)
                }
                for (slot, value) in [k, n, m / 32].enumerated() {
                    var scalar = UInt32(value)
                    encoder.setBytes(&scalar, length: 4, index: slot + 3)
                }
                encoder.dispatchThreadgroups(MTLSize(width: (m / 32) * (n / 64), height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
                ms[index] = (command.gpuEndTime - command.gpuStartTime) * 1000
            }
            if round == 0 {
                precondition(memcmp(outputs[0].contents(), outputs[1].contents(), m * n * 4) == 0,
                             "Projection mismatch at \(m) × \(k) × \(n)")
            } else {
                print("\(m),\(k),\(n),\(round),\(ms[0]),\(ms[1])")
            }
        }
    }
}

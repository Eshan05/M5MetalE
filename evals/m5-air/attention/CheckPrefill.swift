// Run with two Sources/MetalEngine directories, reference first. No model required.
import Foundation
import Metal

let roots = CommandLine.arguments.dropFirst().map { URL(fileURLWithPath: $0) }
precondition(roots.count == 2)
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let width = 2048

func kernel(_ root: URL, _ name: String, _ file: String,
            rows: Int = 0, depth: Int = 0) throws -> MTLComputePipelineState {
    var source = try String(contentsOf: root.appendingPathComponent(file), encoding: .utf8)
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    if rows > 0 {
        let marker = "let mppPrefillSource = \"\"\""
        let start = source.range(of: marker)!.upperBound
        let end = source[start...].range(of: "\"\"\"")!.lowerBound
        source = "#define QUERY_ROWS \(rows)\n#define BLOCK_K \(depth)\n" + String(source[start..<end])
    } else {
        options.mathMode = .safe
    }
    let lib = try device.makeLibrary(source: source, options: options)
    return try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}

func buffer(_ bytes: Int, _ seed: UInt32) -> MTLBuffer {
    let b = device.makeBuffer(length: bytes, options: .storageModeShared)!
    var state = seed
    let ptr = b.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(bytes / 4) {
        state = state &* 1664525 &+ 1013904223
        ptr[i] = Float(Int32(bitPattern: state)) * 0x1p-31
    }
    return b
}

func check(_ pipelines: [MTLComputePipelineState], _ shared: [MTLBuffer], _ size: Int,
           _ constants: [[Int]], _ threads: [Int], _ group: [Int] = [32, 32],
           history: [MTLBuffer] = []) throws {
    let results = pipelines.map { _ in device.makeBuffer(length: size * 4, options: .storageModeShared)! }
    for i in 0...1 {
        memset(results[i].contents(), i == 0 ? 0xff : 0x55, results[i].length)
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipelines[i])
        var buffers = shared + [results[i]]
        if !history.isEmpty { buffers.insert(history[i], at: 1) }
        for (slot, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: slot) }
        for (slot, v) in constants[i].enumerated() {
            var value = UInt32(v)
            enc.setBytes(&value, length: 4, index: buffers.count + slot)
        }
        enc.dispatchThreads(MTLSize(width: threads[i], height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: group[i], height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
    }
    precondition(memcmp(results[0].contents(), results[1].contents(), size * 4) == 0,
                 "Output mismatch for \(pipelines[0].label ?? "") \(constants)")
    if !history.isEmpty {
        precondition(memcmp(history[0].contents(), history[1].contents(), history[0].length) == 0)
    }
}

let conv = try roots.map { try kernel($0, "conv_chunk", "Shaders/lfm3_ops.metal") }
for taps in [3, 11] {
    let history = roots.map { _ in buffer((taps - 1) * width * 4, 17) }
    let weights = buffer(taps * width * 4, 81)
    for n in [1, 2, 7, 8, 9, 16, 17, 31, 33, 79, 511, 512, 1] {
        let args = [n, width, taps]
        try check(conv, [buffer(n * width * 12, UInt32(n)), weights], n * width,
                  [args, args], [width, width * ((n + 7) / 8)], history: history)
    }
}
print("Convolution and rolling history matched")

let attention = try roots.map { try kernel($0, "vision_online_attention", "Shaders/vision_attention.metal") }
for n in [1, 15, 16, 17, 63, 64, 65, 308, 1024, 2049, 8160] {
    try autoreleasepool {
        let padded = (n + 63) / 64 * 64
        let inputs = [1024, 512, 512].enumerated().map { j, cols in
            let b = buffer(padded * cols * 2, UInt32(j + 1))
            let ptr = b.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<(padded * cols) {
                ptr[i] = (ptr[i] & 0x83ff) | 0x3800
            }
            return b
        }
        let args = [n, 16, 8], threads = ((n + 15) / 16) * 16 * 32
        try check(attention, inputs, n * 1024, [args, args], [threads, threads])
    }
}
print("Attention matched including partial tiles")

let file = "Models/LFM3/Text/LFM3GPU.swift"
for (m, rows, old, new) in [(96, 32, 1, 3), (192, 64, 1, 3), (256, 64, 4, 4), (512, 64, 4, 4)] {
    let programs = try roots.enumerated().map { i, root in
        try kernel(root, "proj_nvfp4", file, rows: rows, depth: i == 1 && new == 4 ? 256 : 64)
    }
    for (k, n) in [(2048, 7680), (7680, 2048), (2048, 512)] {
        try autoreleasepool {
            let packed = buffer(k * n / 2, 28)
            let scales = buffer(k * n / 16, 49)
            let bytes = scales.contents().assumingMemoryBound(to: UInt8.self)
            for i in 0..<scales.length { bytes[i] %= 80 }
            let x = buffer(m * k * 2, 88)
            let ptr = x.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<(m * k) { ptr[i] = (ptr[i] & 0x807f) | 0x3e80 }
            let groups = [old, new]
            try check(programs, [packed, scales, buffer(4, 32), x], m * n,
                      groups.map { [k, n, m / rows / $0, 0] }, [m / rows * n, m / rows * n],
                      groups.map { $0 * 32 })
        }
    }
}
print("NVFP4 projections matched")

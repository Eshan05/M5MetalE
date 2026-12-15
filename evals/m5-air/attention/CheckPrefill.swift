// Exercise shipped kernels with deterministic inputs. No model required.
import Foundation
import Metal

let root = URL(fileURLWithPath: CommandLine.arguments[1])
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let width = 2048

func kernel(_ root: URL, _ name: String, _ file: String,
            rows: Int = 0, depth: Int = 0, columns: Int = 32) throws -> MTLComputePipelineState {
    var source = try String(contentsOf: root.appendingPathComponent(file), encoding: .utf8)
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    if rows > 0 {
        let marker = "let mppPrefillSource = \"\"\""
        let start = source.range(of: marker)!.upperBound
        let end = source[start...].range(of: "\"\"\"")!.lowerBound
        source = "#define QUERY_ROWS \(rows)\n#define BLOCK_K \(depth)\n#define TILE_COLUMNS \(columns)\n" + String(source[start..<end])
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

@discardableResult
func check(_ pipelines: [MTLComputePipelineState], _ shared: [MTLBuffer], _ size: Int,
           _ constants: [[Int]], _ threads: [Int], _ group: [Int] = [32, 32],
           history: [MTLBuffer] = []) throws -> MTLBuffer {
    let results = pipelines.map { _ in device.makeBuffer(length: size * 4, options: .storageModeShared)! }
    for i in pipelines.indices {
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
    if pipelines.count == 1 { return results[0] }
    precondition(memcmp(results[0].contents(), results[1].contents(), size * 4) == 0,
                 "Output mismatch for \(pipelines[0].label ?? "") \(constants)")
    if !history.isEmpty {
        precondition(memcmp(history[0].contents(), history[1].contents(), history[0].length) == 0)
    }
    return results[1]
}

// Compare one strip with parallel strips across successive chunks.
let convolution = try kernel(root, "conv_chunk", "Shaders/lfm3_ops.metal")
let conv = [convolution, convolution]
for taps in [3, 11] {
    let history = conv.map { _ in buffer((taps - 1) * width * 4, 17) }
    let weights = buffer(taps * width * 4, 81)
    for n in [1, 2, 7, 8, 9, 16, 17, 31, 33, 79, 511, 512, 1] {
        let args = [n, width, taps]
        try check(conv, [buffer(n * width * 12, UInt32(n)), weights], n * width,
                  [args, args], [width, width * ((n + 7) / 8)], history: history)
    }
}
print("Convolution and rolling history matched")

func halfInput(_ count: Int, seed: UInt32) -> MTLBuffer {
    let b = buffer(count * 2, seed)
    let ptr = b.contents().assumingMemoryBound(to: UInt16.self)
    for i in 0..<count {
        ptr[i] = (ptr[i] & 0x83ff) | 0x3800
    }
    return b
}

// Use a CPU softmax at the edges and centre of a tile. Independent of SIMD
// layout, this covers padded keys, GQA head mapping, scaling and the text gate.
func checkAttention(_ inputs: [MTLBuffer], _ result: MTLBuffer, n: Int, heads: Int, kv: Int,
                    dim: Int, start: Int = 0, window: Int = 0) {
    let q = inputs[0].contents().assumingMemoryBound(to: Float16.self)
    let k = inputs[1].contents().assumingMemoryBound(to: Float16.self)
    let v = inputs[2].contents().assumingMemoryBound(to: Float16.self)
    let values = result.contents().assumingMemoryBound(to: Float.self)
    let scale = 1 / sqrt(Float(dim))
    for (row, head) in [(0, 0), (n / 2, heads / 2), (n - 1, heads - 1)] {
        let query = (row * heads + head) * dim
        let last = inputs.count == 3 ? n : start + row + 1
        let first = window == 0 ? 0 : max(0, last - window)
        let offset = head / (heads / kv) * dim
        let gate: Float = inputs.count == 3 ? 1 :
            1 / (1 + exp(-inputs[3].contents().assumingMemoryBound(to: Float.self)[row * heads + head]))
        var scores = [Float]()
        for t in first..<last {
            let key = t * kv * dim + offset
            var dot: Float = 0
            for i in 0..<dim { dot += Float(q[query + i]) * Float(k[key + i]) }
            scores.append(dot * scale)
        }
        let largest = scores.max()!
        let weights = scores.map { exp($0 - largest) }
        let total = weights.reduce(0, +)
        for i in [0, dim / 2, dim - 1] {
            var acc: Float = 0
            for j in weights.indices { acc += weights[j] * Float(v[(first + j) * kv * dim + offset + i]) }
            let expected = gate * acc / total
            // The Metal path rounds unnormalized probabilities to Float16.
            precondition(abs(values[query + i] - expected) < 0.001,
                         "Attention mismatch at n=\(n), start=\(start), window=\(window), head=\(head)")
        }
    }
    withExtendedLifetime((inputs, result)) {}
}

let attention = try kernel(root, "vision_online_attention", "Shaders/vision_attention.metal")
for n in [1, 15, 16, 17, 63, 64, 65, 308, 1024, 2049, 8160] {
    try autoreleasepool {
        let padded = (n + 63) / 64 * 64
        let inputs = [1024, 512, 512].enumerated().map { j, cols in
            halfInput(padded * cols, seed: UInt32(j + 1))
        }
        let args = [n, 16, 8], threads = ((n + 15) / 16) * 16 * 32
        let result = try check([attention], inputs, n * 1024, [args], [threads])
        checkAttention(inputs, result, n: n, heads: 16, kv: 8, dim: 64)
    }
}
print("Attention matched including partial tiles")

// The sliding path receives an already cropped history. Test both edges
// of the mask, partially filled groups and prefixes beyond the ring size.
let causal = try kernel(root, "attention_prefill", "Shaders/lfm3_prefill.metal")
// Compare the actual multi-dispatch softmax to a single pass. Use a
// different sentinel on the output tail to detect stores to padded queries.
let banded = try kernel(root, "attention_prefill_banded", "Shaders/lfm3_prefill.metal")
func checkBands(_ inputs: [MTLBuffer], _ expected: MTLBuffer, _ args: [Int]) throws {
    let n = args[0], start = args[1], heads = args[2], kvHeads = args[3]
    let groups = ((n + 15) / 16) * ((heads + 3) / 4)
    let state = buffer(((n + 15) / 16) * 16 * heads * 8, 13)
    let output = buffer(expected.length + 16 * heads * 128 * 4, 11)
    memset(output.contents(), 0xa5, output.length)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(banded)
    enc.setBuffer(output, offset: 0, index: 4)
    enc.setBuffer(state, offset: 0, index: 10)
    let band = 4096
    for origin in stride(from: 0, to: start + n, by: band) {
        for (index, input) in inputs.enumerated() {
            let offset = (index == 1 || index == 2) ? origin * kvHeads * 128 * 2 : 0
            enc.setBuffer(input, offset: offset, index: index)
        }
        for (slot, x) in (args + [origin, band]).enumerated() {
            var value = UInt32(x)
            enc.setBytes(&value, length: 4, index: slot < 5 ? slot + 5 : slot + 6)
        }
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let error = cb.error { throw error }
    precondition(memcmp(output.contents(), expected.contents(), expected.length) == 0,
                 "Band output mismatch at \(args)")
    let guardBytes = UnsafeRawBufferPointer(start: output.contents() + expected.length,
                                           count: output.length - expected.length)
    precondition(guardBytes.allSatisfy { $0 == 0xa5 }, "Padded output write at \(args)")
}
var bandChecks = 0
var checked = 0
for (heads, kvHeads) in [(16, 4), (6, 2)] {
    for (start, window) in [(0, 0), (63, 0), (511, 0), (0, 256), (255, 256), (256, 256), (31, 32),
                            (4096 - 32, 0), (8191, 0), (32256, 0)] {
        for n in [32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 383, 384, 385, 511, 512] {
            try autoreleasepool {
                let blocks = (n + 15) / 16
                let kvCount = ((start + n + 63) / 64) * 64 * kvHeads * 128
                let inputs = [halfInput(blocks * 16 * heads * 128, seed: UInt32(1 + n)),
                              halfInput(kvCount, seed: UInt32(2 + start)),
                              halfInput(kvCount, seed: UInt32(3 + window)),
                              buffer(n * heads * 4, 17)]
                let args = [n, start, heads, kvHeads, window]
                let threads = blocks * ((heads + 3) / 4) * 128
                let result = try check([causal], inputs, n * heads * 128, [args], [threads], [128])
                checkAttention(inputs, result, n: n, heads: heads, kv: kvHeads, dim: 128,
                               start: start, window: window)
                if window == 0 && start + n > 4096 {
                    try checkBands(inputs, result, args)
                    bandChecks += 1
                }
            }
            checked += 1
        }
    }
}
print("Causal and sliding attention matched in \(checked) cases, including \(bandChecks) band checks")

// Independent mask oracle. Zero query and gate give uniform attention
// and a gate of 0.5. A ramp in V makes the result half the interval midpoint.
for (start, n, window) in [(0, 65, 0), (63, 257, 0), (511, 511, 0), (255, 512, 256), (31, 129, 32)] {
    let blocks = (n + 15) / 16, rows = ((start + n + 63) / 64) * 64
    let query = buffer(blocks * 16 * width * 2, 0), gate = buffer(n * 16 * 4, 0)
    memset(query.contents(), 0, query.length)
    memset(gate.contents(), 0, gate.length)
    let values = halfInput(rows * 512, seed: 3)
    let ramp = values.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(rows * 512) { ramp[i] = Float16(i / 512 + i % 512) }
    let args = [n, start, 16, 4, window]
    let result = try check([causal], [query, halfInput(rows * 512, seed: 2), values, gate],
                           n * width, [args], [blocks * 512], [128])
    let out = result.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(n * width) {
        let last = start + i / width
        let first = window == 0 ? 0 : max(0, last + 1 - window)
        let offset = (i % width) / 512 * 128 + i % 128
        let expected = Float(first + last + 2 * offset) * 0.25
        precondition(abs(out[i] - expected) < 0.0001, "Incorrect mask or head at \(args), element \(i)")
    }
    withExtendedLifetime(result) {}
}
print("Causal and sliding attention matched the gated interval means")

let file = "Models/LFM3/Text/LFM3GPU.swift"
// Each padded bucket, including short final groups, plus unchunked media.
let baseline = try kernel(root, "proj_nvfp4", file, rows: 32, depth: 64)
for (m, rows, columns, depth, groups) in [
    (32, 32, 16, 128, 1), (64, 32, 16, 128, 2), (96, 32, 32, 256, 3),
    (128, 64, 32, 64, 2), (160, 32, 32, 256, 5), (192, 64, 32, 256, 3),
    (224, 32, 32, 256, 7), (256, 64, 32, 256, 4), (288, 32, 32, 256, 3),
    (320, 64, 32, 256, 5), (352, 32, 32, 256, 4), (384, 64, 32, 256, 3),
    (416, 32, 32, 256, 7), (448, 64, 32, 256, 7), (480, 32, 32, 256, 4),
    (512, 64, 32, 256, 4), (544, 32, 32, 64, 1), (768, 64, 32, 256, 4),
    (1024, 64, 32, 256, 4),
] {
    let current = try kernel(root, "proj_nvfp4", file, rows: rows, depth: depth, columns: columns)
    let rowTiles = m / rows
    let groupsM = (rowTiles + groups - 1) / groups
    for (k, n) in [(2048, 7680), (7680, 2048), (2048, 512)] {
        try autoreleasepool {
            let packed = buffer(k * n / 2, 28)
            let scales = buffer(k * n / 16, 49)
            let bytes = scales.contents().assumingMemoryBound(to: UInt8.self)
            for i in 0..<scales.length { bytes[i] %= 80 }
            let x = buffer(m * k * 2, 88)
            let ptr = x.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<(m * k) { ptr[i] = (ptr[i] & 0x807f) | 0x3e80 }
            try check([baseline, current], [packed, scales, buffer(4, 32), x], m * n,
                      [[k, n, m / 32, 0, m / 32], [k, n, groupsM, 0, rowTiles]],
                      [m / 32 * n, groupsM * (n / columns) * groups * 32], [32, groups * 32])
        }
    }
}
print("NVFP4 projections matched")

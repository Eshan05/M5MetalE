// Run against the release library. No checkpoint needed. Compare inputs to the
// unchanged final reduction, including rows near both dispatch boundaries.
import Foundation
import Metal
import MetalEngine

let context = try MetalContext()
guard context.device.supportsFamily(.apple10) else { fatalError("Requires Apple GPU family 10") }
let pack = try context.pipeline("cache_pack_q8", in: "lfm3_gqa")
let single = try context.pipeline("attention_q8", in: "lfm3_gqa")
let grouped = try context.pipeline("attention_gqa4_q8", in: "lfm3_gqa")
let lengths = [128, 256, 257, 258, 259, 319, 320, 321, 511, 512, 513, 1024, 2047,
               4095, 4096, 4097, 4351, 4352, 4353, 7936, 8191, 8192, 8193, 32640, 32768]
let rows = 32768 * 4
let source = context.device.makeBuffer(length: rows * 512)!
let query = context.device.makeBuffer(length: 16 * 512)!
var seed: UInt64 = 378511

@MainActor func fill(_ buffer: MTLBuffer) {
    let x = buffer.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(buffer.length / 4) {
        seed = seed &* 6364136223846793005 &+ 1442695040888963407
        x[i] = Float(Int32(truncatingIfNeeded: seed >> 32)) * 0x1p-31 * Float(i % 7)
    }
}

@MainActor func cache() throws -> MTLBuffer {
    fill(source)
    let buffer = context.device.makeBuffer(length: rows * 136)!
    try context.runGroups(pack, buffers: [(source, 0), (buffer, 1)], constants: [(0, 2)],
                          groups: rows, threadsPerGroup: 32)
    return buffer
}

fill(query)
let keys = try cache()
let values = try cache()
for n in lengths {
    let tile = n >= 8192 ? 512 : n <= 256 ? 128 : n <= 4096 ? 64 : 256
    let count = 16 * ((n + tile - 1) / tile)
    let partial = context.device.makeBuffer(length: count * 512)!
    let stats = context.device.makeBuffer(length: count * 8)!
    var reference = Data()
    for (kernel, share) in [(single, 1), (grouped, 4)] {
        // Distinct sentinels expose missing stores even if both arms skip a tail.
        for buffer in [partial, stats] {
            memset(buffer.contents(), Int32(share), buffer.length)
        }
        try context.runGroups(kernel,
            buffers: [(query, 0), (keys, 1), (values, 2), (partial, 3), (stats, 4)],
            constants: [(16, 5), (4, 6), (0, 7), (UInt32(n), 8), (UInt32(tile), 9)],
            groups: count / share, threadsPerGroup: 128)
        let bytes = Data(bytes: partial.contents(), count: partial.length)
            + Data(bytes: stats.contents(), count: stats.length)
        if share == 1 { reference = bytes }
        else { precondition(bytes == reference, "Different results at length \(n)") }
    }
}
print("Matched all partials and statistics at \(lengths.count) lengths")

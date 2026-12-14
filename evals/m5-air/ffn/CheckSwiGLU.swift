// Run from the repository root. Compare every packed activation before w2.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let k = 2048, n = 7680

func buffer(_ bytes: Int) -> MTLBuffer {
    device.makeBuffer(length: bytes, options: .storageModeShared)!
}

var seed: UInt32 = 5723
func randomBits() -> UInt32 {
    seed = seed &* 1664525 &+ 1013904223
    return seed
}

func weights(_ global: Float) -> [MTLBuffer] {
    let packed = buffer(n * k / 2), scales = buffer(n * k / 16), g = buffer(4)
    let p = packed.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<(packed.length / 4) { p[i] = randomBits() }
    let s = scales.contents().assumingMemoryBound(to: UInt8.self)
    for i in 0..<scales.length { s[i] = UInt8(randomBits() >> 26) }
    g.contents().storeBytes(of: global, as: Float.self)
    return [packed, scales, g]
}

let w1 = weights(0.02343), w3 = weights(0.01315)
let path = "Sources/MetalEngine/"
let driver = try String(contentsOfFile: path + "Models/LFM3/Text/LFM3GPU.swift", encoding: .utf8)
let start = driver.range(of: "let mppPrefillSource = \"\"\"")!.upperBound
let end = driver[start...].range(of: "\"\"\"")!.lowerBound
let source = String(driver[start..<end])

func pipeline(_ msl: String, _ name: String, safe: Bool) throws -> MTLComputePipelineState {
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    if safe { options.mathMode = .safe }
    let lib = try device.makeLibrary(source: msl, options: options)
    return try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}

let ops = try String(contentsOfFile: path + "Shaders/lfm3_ops.metal", encoding: .utf8)
let activation = try pipeline(ops, "swiglu_bf16", safe: true)
print("tokens,round,first,separate_ms,fused_ms")
for m in [2, 33, 65, 96, 97, 128, 129, 192, 201, 247, 288, 320, 321, 384, 391, 448, 480, 511, 512] {
    try autoreleasepool {
        let mp = (m + 31) / 32 * 32
        let rows = mp > 64 && mp % 64 == 0 ? 64 : 32
        let cols = mp <= 64 ? 16 : 32
        let depth = mp <= 64 ? 128 : mp == 128 ? 64 : 256
        let tiles = mp / rows
        let simds: Int
        switch tiles {
        case 1, 2, 5, 7: simds = tiles
        case 3, 6, 9: simds = 3
        case 13: simds = 7
        default: simds = 4
        }
        let groups = (tiles + simds - 1) / simds
        let defs = "#define QUERY_ROWS \(rows)\n#define BLOCK_K \(depth)\n#define TILE_COLUMNS \(cols)\n"
        let plain = try pipeline(defs + source, "proj_nvfp4", safe: false)
        let fused = try pipeline("#define FUSE_SWIGLU\n" + defs + source, "proj_nvfp4", safe: true)
        let x = buffer(mp * k * 2), gate = buffer(mp * n * 4), up = buffer(mp * n * 4)
        let a = x.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<(mp * k) {
            a[i] = i < m * k ? UInt16((Float(Int32(bitPattern: randomBits())) * 0x1p-30).bitPattern >> 16) : 0
        }
        let before = buffer(mp * n * 2), after = buffer(mp * n * 2)
        memset(before.contents(), 0xff, before.length)
        memset(after.contents(), 0x55, after.length)

        func run(_ combine: Bool) throws -> Double {
            let cb = queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            func bind(_ buffers: [MTLBuffer], _ constants: [Int]) {
                for (j, b) in buffers.enumerated() { e.setBuffer(b, offset: 0, index: j) }
                for (j, c) in constants.enumerated() {
                    var u = UInt32(c)
                    e.setBytes(&u, length: 4, index: j + buffers.count)
                }
            }
            func project(_ weights: [MTLBuffer], _ dest: MTLBuffer) {
                e.setComputePipelineState(combine ? fused : plain)
                bind(weights + [x, dest], [k, n, groups, 0, tiles])
                if combine {
                    for (j, b) in w3.enumerated() { e.setBuffer(b, offset: 0, index: 10 + j) }
                }
                e.dispatchThreadgroups(.init(width: groups * (n / cols), height: 1, depth: 1),
                                       threadsPerThreadgroup: .init(width: simds * 32, height: 1, depth: 1))
            }
            for _ in 0..<3 {
                if combine {
                    project(w1, after)
                } else {
                    project(w1, gate)
                    project(w3, up)
                    e.setComputePipelineState(activation)
                    bind([gate, up, before], [m * n])
                    e.dispatchThreads(.init(width: mp * n, height: 1, depth: 1),
                                      threadsPerThreadgroup: .init(width: 256, height: 1, depth: 1))
                }
            }
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            return (cb.gpuEndTime - cb.gpuStartTime) * 1000 / 3
        }
        for r in 0...12 {
            let reverse = r.isMultiple(of: 2)
            let first = try run(reverse), second = try run(!reverse)
            precondition(memcmp(before.contents(), after.contents(), after.length) == 0, "Mismatch at \(m)")
            if r > 0 {
                print(m, r, reverse ? "fused" : "separate", reverse ? second : first,
                      reverse ? first : second, separator: ",")
            }
        }
    }
}

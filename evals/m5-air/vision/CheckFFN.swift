// Compile the shipped M5 vision shader and its three-dispatch reference.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
func read(_ path: String) throws -> String { try String(contentsOfFile: path, encoding: .utf8) }
let source = try read("Sources/MetalEngine/Models/LFM3/Vision/VisionGPU.swift").components(
    separatedBy: "private static let mppSource = \"\"\"")[1].components(
        separatedBy: "kernel void vision_to_half")[0]
let act =
    "kernel void swiglu_bf16"
    + (try read("Sources/MetalEngine/Shaders/lfm3_ops.metal")).components(
        separatedBy: "kernel void swiglu_bf16")[1].components(separatedBy: "// silu * gate")[0]
let fused = try read("Sources/MetalEngine/Shaders/audio_tensorops.metal")
func pipeline(_ name: String, _ src: String) throws -> MTLComputePipelineState {
    let opt = MTLCompileOptions()
    opt.languageVersion = .version4_0
    opt.mathMode = name == "proj" ? .fast : .safe
    let lib = try device.makeLibrary(source: src, options: opt)
    return try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}
let post = try pipeline("swiglu_bf16", source + act)
func input(_ count: Int, _ seed: UInt32) -> MTLBuffer {
    let buffer = device.makeBuffer(length: count * 2)!
    var state = seed
    let dst = buffer.contents().assumingMemoryBound(to: UInt16.self)
    for i in 0..<count {
        state = state &* 1_664_525 &+ 1_013_904_223
        dst[i] = UInt16((state >> 16) & 0x83ff) | 0x3a00
    }
    return buffer
}
let projection = try pipeline("proj", source)
let fusedProjection = try pipeline("vision_fused_swiglu", fused)
let k = 1024
let n = 2560
let w1 = input(k * n, 15)
let w3 = input(k * n, 3451)

for rows in [32, 96, 160, 224, 256, 288, 320, 416, 480, 512, 544, 1024, 1056, 2016, 4096, 8160, 8192] {
    try autoreleasepool {
        let a = input(rows * k, 245)
        let up = device.makeBuffer(length: rows * n * 4)!
        let gate = device.makeBuffer(length: rows * n * 4)!
        let ref = device.makeBuffer(length: rows * n * 2)!
        let test = device.makeBuffer(length: rows * n * 2)!

        // First produce a reference, then check both shipped threadgroup sizes.
        for width in [1, 8, 16] {
            let reference = width == 1
            let p = reference ? projection : fusedProjection
            precondition(width * 32 <= p.maxTotalThreadsPerThreadgroup && p.threadExecutionWidth == 32)
            let dest = reference ? ref : test
            memset(dest.contents(), reference ? 0x55 : 0xff, dest.length)
            let cmd = queue.makeCommandBuffer()!
            let e = cmd.makeComputeCommandEncoder()!
            func run(
                _ state: MTLComputePipelineState, _ buffers: [MTLBuffer], _ const: [Int],
                _ threads: Int,
                _ groups: Int
            ) {
                e.setComputePipelineState(state)
                for (i, b) in buffers.enumerated() { e.setBuffer(b, offset: 0, index: i) }
                for (i, c) in const.enumerated() {
                    var x = UInt32(c)
                    e.setBytes(&x, length: 4, index: i + buffers.count)
                }
                e.dispatchThreadgroups(
                    MTLSize(width: groups, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            }
            let tiles = (rows / 32) * (n / (reference ? 64 : 32))
            let groups = (tiles + width - 1) / width
            if reference {
                run(p, [a, w1, up], [k, n, rows / 32], 32, groups)
                run(p, [a, w3, gate], [k, n, rows / 32], 32, groups)
                run(post, [up, gate, dest], [rows * n], 32, rows * n / 32)
            } else {
                run(p, [a, w1, w3, dest], [k, n, rows / 32], width * 32, groups)
            }
            e.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            if let err = cmd.error { throw err }
            if !reference {
                precondition(memcmp(ref.contents(), dest.contents(), dest.length) == 0,
                             "BF16 mismatch at \(rows) rows with \(width) SIMD groups")
            }
        }
    }
}
print("Both vision FFN schedules matched the unfused reference")

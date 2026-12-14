// Compile the shipped M5 vision shader and its three-dispatch reference.
// Only the diagnostic sweep substitutes other tile shapes and band sizes.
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
struct Variant {
    let m, n, g, band: Int
    let fuse: Bool
    var tag: String { "\(fuse ? "f" : "p")\(m)x\(n)g\(g)b\(band)" }
    func build() throws -> MTLComputePipelineState {
        if !fuse { return try pipeline("proj", source) }
        let candidate =
            fused
            .replacingOccurrences(
                of: "compute_fused_swiglu<32, 32, 32>", with: "compute_fused_swiglu<\(m), \(n), \(band)>"
            )
            .replacingOccurrences(
                of: "rowTiles * (outputWidth / 32)", with: "rowTiles * (outputWidth / \(n))")
        return try pipeline("vision_fused_swiglu", candidate)
    }
}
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
var variants = [
    Variant(m: 32, n: 64, g: 1, band: 32, fuse: false),
    Variant(m: 32, n: 32, g: 16, band: 32, fuse: true),
    Variant(m: 32, n: 32, g: 8, band: 32, fuse: true),
]
if CommandLine.arguments.contains("--sweep") {
    for (m, n) in [(32, 32), (32, 64), (64, 32), (16, 32), (32, 16)] {
        for g in [1, 2, 4, 8, 16] where g * m * n <= 16384 {
            for band in [8, 16, 32] {
                if m == 32 && n == 32 && band == 32 && (g == 8 || g == 16) { continue }
                variants.append(Variant(m: m, n: n, g: g, band: band, fuse: true))
            }
        }
    }
}
let kernels = try variants.map { ($0, try $0.build()) }
let k = 1024
let n = 2560
let w1 = input(k * n, 15)
let w3 = input(k * n, 3451)
print("rows,variant,round,ms,match,limit")
for rows in [32, 96, 160, 224, 256, 288, 320, 416, 480, 512, 544, 1024, 1056, 2016, 4096, 8160, 8192] {
    try autoreleasepool {
        let a = input(rows * k, 245)
        let up = device.makeBuffer(length: rows * n * 4)!
        let gate = device.makeBuffer(length: rows * n * 4)!
        let ref = device.makeBuffer(length: rows * n * 2)!
        let test = device.makeBuffer(length: rows * n * 2)!

        for r in 0...10 {
            for off in kernels.indices {
                let idx = ((r / 2) * 5 + (r % 2 == 0 ? off : kernels.count - 1 - off)) % kernels.count
                let (v, p) = kernels[idx]
                if rows % v.m != 0 { continue }
                precondition(v.g * 32 <= p.maxTotalThreadsPerThreadgroup && p.threadExecutionWidth == 32)
                let dest = idx == 0 ? ref : test
                if r == 0 { memset(dest.contents(), idx == 0 ? 0x55 : 0xff, dest.length) }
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
                let groups = ((rows / v.m) * (n / v.n) + v.g - 1) / v.g
                let reps = max(1, 1024 / rows)
                for _ in 0..<reps {
                    if v.fuse {
                        run(p, [a, w1, w3, dest], [k, n, rows / v.m], v.g * 32, groups)
                    } else {
                        run(p, [a, w1, up], [k, n, rows / v.m], v.g * 32, groups)
                        run(p, [a, w3, gate], [k, n, rows / v.m], v.g * 32, groups)
                        run(post, [up, gate, dest], [rows * n], 32, rows * n / 32)
                    }
                }
                e.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                if let err = cmd.error { throw err }
                let equal = memcmp(ref.contents(), dest.contents(), dest.length) == 0
                precondition(equal, "BF16 output mismatch at \(rows) rows with \(v.tag)")
                print(
                    "\(rows),\(v.tag),\(r),\((cmd.gpuEndTime-cmd.gpuStartTime)*1000/Double(reps)),\(equal),\(p.maxTotalThreadsPerThreadgroup)"
                )
            }
        }
    }
}

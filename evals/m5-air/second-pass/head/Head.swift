import Foundation
import Metal
@testable import MetalEngine

struct Fixture: Decodable { let prefix: [Int] }
let args = CommandLine.arguments
let ctx = try MetalContext()
let source = try ctx.shaderSource("nvfp4_gemv") + "\n" + String(contentsOfFile: args[1], encoding: .utf8)
let options = MTLCompileOptions()
options.mathMode = .safe
let library = try ctx.device.makeLibrary(source: source, options: options)
let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: ctx, quantizedHead: true)
let head = model.fastHead!, w = head.mppBuffers
let n = head.rows, d = head.cols
precondition(n == 128000 && d == 2048 && ctx.device.supportsFamily(.apple10))
let logits = ctx.device.makeBuffer(length: n * 4)!
let tiles = ctx.device.makeBuffer(length: n * 4)!
let result = ctx.device.makeBuffer(length: 8)!
let split = try ctx.pipeline("argmax_logit_tiles", in: "lfm3_ops")
let reduce = try ctx.pipeline("argmax_reduce_tiles", in: "lfm3_ops")
let finish = try ctx.device.makeComputePipelineState(function: library.makeFunction(name: "finishWinner")!)
let standard: [UInt32] = [124899, 125012, 125015, 125032]
let arms = [1, -1, 2, -2, 4, -4] // Negative values mean fused selection.
let pipelines = try Dictionary(uniqueKeysWithValues: arms.map { arm in
    let p = try arm < 0
        ? ctx.device.makeComputePipelineState(function: library.makeFunction(name: "select\(-arm)")!)
        : ctx.pipeline("gemv_nvfp4_s\(arm)", in: "nvfp4_gemv")
    precondition(p.threadExecutionWidth == 32 && n.isMultiple(of: abs(arm)))
    return (arm, p)
})

@MainActor func measure(_ arm: Int, _ x: MTLBuffer, _ skip: [UInt32], _ repetitions: Int) throws
    -> (score: UInt32, id: Int, us: Double) {
    let mask = ctx.buffer(skip.isEmpty ? [0] : skip)!
    let groups = n / (arm == -1 ? 4 : abs(arm))
    let p = pipelines[arm]!
    let inputs = [(w.packed, 0), (w.scales, 1), (w.global, 2), (x, 3)]
    let dims = [(UInt32(n), 5), (UInt32(d), 6)]
    try ctx.beginBatch()
    for _ in 0..<repetitions {
        if arm < 0 {
            try ctx.runGroups(p, buffers: inputs + [(tiles, 4), (mask, 7)],
                              constants: dims + [(UInt32(skip.count), 8)], groups: groups, threadsPerGroup: arm == -1 ? 128 : 32)
            try ctx.runGroups(finish, buffers: [(tiles, 0), (result, 1)],
                              constants: [(UInt32(groups), 2)], groups: 1, threadsPerGroup: 256)
        } else {
            try ctx.runGroups(p, buffers: inputs + [(logits, 4)], constants: dims, groups: groups, threadsPerGroup: 32)
            try ctx.runGroups(split, buffers: [(logits, 0), (tiles, 1), (mask, 3)],
                              constants: [(UInt32(n), 2), (UInt32(skip.count), 4)],
                              groups: n / 1024, threadsPerGroup: 128)
            try ctx.runGroups(reduce, buffers: [(tiles, 0), (result, 1)],
                              constants: [(UInt32(n / 1024), 2)], groups: 1, threadsPerGroup: 1)
        }
    }
    let us = try ctx.endBatch() * 1e6 / Double(repetitions)
    let ptr = result.contents().assumingMemoryBound(to: Float.self)
    precondition(ptr[0].isFinite && (0..<n).contains(Int(ptr[1])) && us > 0)
    return (ptr[0].bitPattern, Int(ptr[1]), us)
}

let fixtures = try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
let zero = ctx.buffer([Float](repeating: 0, count: d))!
for arm in arms {
    let tie = try measure(arm, zero, [0, 1, 2, 3, 4, 5], 1)
    precondition(tie.id == 6 && Float(bitPattern: tie.score) == 0)
}
print("sample,round,arm,id,score_bits,gpu_us,thermal")
for (i, fixture) in fixtures.enumerated() {
    let length = [64, 127, 256, 512][i % 4]
    let session = try LFM3Session(engine: model, maxContext: 1024, fullAttentionCache: .int8)
    var ids = Array(fixture.prefix.prefix(length))
    for j in 0..<4 {
        let x = ctx.buffer(try model.speechHidden(ids, session: session))!
        let best = try measure(1, x, standard, 1)
        ids = [best.id]
        let sample = i * 4 + j
        let skip = [standard, [], standard + [UInt32(best.id)], standard][j]
        let control = try measure(1, x, skip, 1)
        precondition(!skip.contains(UInt32(control.id)))
        // Exclude one warmup per arm. Each sample sees a rotation and its reverse.
        let k = sample % arms.count
        let order = Array(arms[k...] + arms[..<k])
        for (round, sequence) in [arms, order, Array(order.reversed())].enumerated() {
            for a in sequence {
                let value = try measure(a, x, skip, round == 0 ? 1 : 8)
                precondition(value.id == control.id && value.score == control.score)
                if round > 0 {
                    print("\(sample),\(round),\(a),\(value.id),\(value.score),\(value.us),\(ProcessInfo.processInfo.thermalState.rawValue)")
                }
            }
        }
    }
}

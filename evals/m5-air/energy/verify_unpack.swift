// Compare the shipped four-row GPU kernels with the previous unpacking at
// identical geometry. Use the testable release build from endurance.zsh.
import Foundation
import Metal
@testable import MetalEngine

let original = try MetalContext()
let optimized = try MetalContext(projectionLayout: .fourRows)
precondition(original.device.registryID == optimized.device.registryID)
let model = try LFM3GPUModel(
    leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: optimized, quantizedHead: true
)
var seed: UInt64 = 0x00171289
@MainActor func activation() -> MTLBuffer {
    optimized.buffer((0..<2048).map { _ -> Float in
        seed = seed &* 6364136223846793005 &+ 1
        return Float(Int32(truncatingIfNeeded: seed >> 32)) * 0x1p-30
    })!
}

let inputs = model.layers.map { _ in activation() }
let headInput = activation()
@MainActor func projections(_ ctx: MetalContext, sentinel: Int32) throws -> [Data] {
    let gate = try ctx.pipeline("gemv_nvfp4_swiglu_pair", in: "nvfp4_gemv")
    let down = try ctx.pipeline("gemv_nvfp4_s4", in: "nvfp4_gemv")
    var outputs: [MTLBuffer] = []
    func destination(_ count: Int) -> MTLBuffer {
        let buffer = ctx.device.makeBuffer(length: count * 4, options: .storageModeShared)!
        memset(buffer.contents(), sentinel, buffer.length)
        outputs.append(buffer)
        return buffer
    }

    try ctx.beginBatch()
    for (layer, input) in zip(model.layers, inputs) {
        let a = layer.w1.mppBuffers, b = layer.w3.mppBuffers, w = layer.w2.mppBuffers
        let hidden = destination(7680)
        try ctx.runGroups(gate, buffers: [
            (a.packed, 0), (a.scales, 1), (a.global, 2), (input, 3), (hidden, 4),
            (b.packed, 7), (b.scales, 8), (b.global, 9)
        ], constants: [(7680, 5), (2048, 6)], groups: 960, threadsPerGroup: 128)
        try ctx.runGroups(down, buffers: [
            (w.packed, 0), (w.scales, 1), (w.global, 2), (hidden, 3), (destination(2048), 4)
        ], constants: [(2048, 5), (7680, 6)], groups: 256, threadsPerGroup: 64)
    }
    let vocab = model.fastHead!.mppBuffers
    try ctx.runGroups(down, buffers: [
        (vocab.packed, 0), (vocab.scales, 1), (vocab.global, 2), (headInput, 3), (destination(128000), 4)
    ], constants: [(128000, 5), (2048, 6)], groups: 32000, threadsPerGroup: 32)
    _ = try ctx.endBatch()
    return outputs.map { Data(bytes: $0.contents(), count: $0.length) }
}

let reference = try projections(original, sentinel: 1)
let actual = try projections(optimized, sentinel: 2)
precondition(reference.count == 49 && actual.count == reference.count)
for i in reference.indices {
    precondition(reference[i] == actual[i], "Mismatch at output \(i) (gate/down pairs, then vocabulary)")
}
print("Matched", actual.reduce(0) { $0 + $1.count / 4 }, "FP32 values byte for byte")

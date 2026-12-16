// Compare each shipped M5 projection layout with the previous unpacking at
// identical geometry. Use the testable release build from endurance.zsh.
import Foundation
import Metal
@testable import MetalEngine

let original = try MetalContext()
// Build the scalar reference independently. Every production layout now
// uses the vector unpacker on M5, including the default one.
let options = MTLCompileOptions()
options.mathMode = .safe
let referenceLibrary = try original.device.makeLibrary(source: original.shaderSource("nvfp4_gemv"), options: options)
let optimized = try MetalContext(projectionLayout: .fourRows)
precondition(original.device.registryID == optimized.device.registryID)
// Exercise a full task plus a tail. Cover zero blocks, negative zero,
// FP4 midpoint ties, and changing scales across consecutive blocks.
func verifyHeadPacking(_ ctx: MetalContext) throws {
    let rows = 65_539
    let ties: [Float] = [0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25,
                         1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5, 6]
    var bits = [UInt16](repeating: 0, count: rows * 16)
    for row in 1..<rows {
        let scale = Float((row % 448) + 1) / 448
        for j in ties.indices {
            bits[row * 16 + j] = UInt16((ties[j] * scale).bitPattern >> 16)
        }
    }
    let expected = NVFP4Matrix.quantize(bf16: bits, rows: rows, cols: 16)
    let (packed, scales, global) = try bits.withUnsafeBytes {
        try NVFP4Matrix.packHead(ctx, bf16: $0, rows: rows, cols: 16)
    }
    precondition(expected.packed.withUnsafeBytes { memcmp($0.baseAddress!, packed.contents(), $0.count) == 0 })
    precondition(expected.scales.withUnsafeBytes { memcmp($0.baseAddress!, scales.contents(), $0.count) == 0 })
    precondition(expected.globalScale.bitPattern == global.contents().load(as: UInt32.self))
}
try verifyHeadPacking(original)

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
@MainActor func projections(rows: Int, reference: Bool) throws -> [Data] {
    let ctx = reference ? original : optimized
    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        if !reference { return try ctx.pipeline(name, in: "nvfp4_gemv") }
        guard let function = referenceLibrary.makeFunction(name: name) else {
            throw MetalEngineError.functionNotFound(name)
        }
        return try ctx.device.makeComputePipelineState(function: function)
    }
    let gate = try pipeline(rows == 1 ? "gemv_nvfp4_swiglu" : "gemv_nvfp4_swiglu_pair")
    let down = try pipeline("gemv_nvfp4_s\(rows)")
    let threads = rows == 4 ? 64 : 256
    var outputs: [MTLBuffer] = []
    func destination(_ count: Int) -> MTLBuffer {
        let buffer = ctx.device.makeBuffer(length: count * 4, options: .storageModeShared)!
        memset(buffer.contents(), reference ? 1 : 2, buffer.length)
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
        ], constants: [(7680, 5), (2048, 6)], groups: rows == 1 ? 1920 : 960, threadsPerGroup: 128)
        try ctx.runGroups(down, buffers: [
            (w.packed, 0), (w.scales, 1), (w.global, 2), (hidden, 3), (destination(2048), 4)
        ], constants: [(2048, 5), (7680, 6)], groups: 2048 / (threads / 32 * rows), threadsPerGroup: threads)
    }
    let vocab = model.fastHead!.mppBuffers
    try ctx.runGroups(down, buffers: [
        (vocab.packed, 0), (vocab.scales, 1), (vocab.global, 2), (headInput, 3), (destination(128000), 4)
    ], constants: [(128000, 5), (2048, 6)], groups: 128000 / rows, threadsPerGroup: 32)
    _ = try ctx.endBatch()
    return outputs.map { Data(bytes: $0.contents(), count: $0.length) }
}

for rows in [1, 2, 4] {
    let reference = try projections(rows: rows, reference: true)
    let actual = try projections(rows: rows, reference: false)
    precondition(reference.count == 49 && actual.count == reference.count)
    for i in reference.indices {
        precondition(reference[i] == actual[i], "Mismatch at output \(i) for \(rows) rows per SIMD")
    }
    print("Matched", actual.reduce(0) { $0 + $1.count / 4 }, "FP32 values byte for byte at", rows, "rows per SIMD")
}

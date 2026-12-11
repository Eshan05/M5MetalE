// Byte-compare the two results after one step and after repeated accumulation.
// Requires the compiled MetalEngine library and an M5. No model weights needed.
import Foundation
import Metal
import MetalEngine

let ctx = try MetalContext()
let add = try ctx.pipeline("rms_norm_rows_add", in: "lfm3_ops")
let normalize = try ctx.pipeline("rms_norm_rows", in: "lfm3_ops")
let fused = try ctx.pipeline("rms_residual_norm", in: "lfm3_ops")
var seed: UInt64 = 824612
@MainActor func vector(_ scale: Float) -> MTLBuffer {
    ctx.buffer((0..<2048).map { _ -> Float in
        seed = seed &* 6364136223846793005 &+ 1
        return Float(Int32(truncatingIfNeeded: seed >> 32)) * 0x1p-31 * scale
    })!
}

for i in 0..<25 {
    let input = vector([0, 1e-6, 1, 127, 0.25][i % 5])
    let post = vector(1.1), base = vector(0.01), norm = vector(1.2)
    let eps = ctx.buffer([Float(1e-5)])!
    var reference = Data()
    for isFused in [false, true] {
        let hidden = vector(0), out = vector(1)
        memcpy(hidden.contents(), base.contents(), base.length)
        try ctx.beginBatch()
        for _ in 0..<(i < 5 ? 1 : 256) {
            if isFused {
                try ctx.runGroups(fused,
                    buffers: [(input, 0), (post, 1), (hidden, 2), (norm, 3), (out, 4), (eps, 5)],
                    groups: 1, threadsPerGroup: 128)
            } else {
                try ctx.runGroups(add, buffers: [(input, 0), (post, 1), (hidden, 2), (eps, 4)],
                    constants: [(2048, 3)], groups: 1, threadsPerGroup: 128)
                try ctx.runGroups(normalize, buffers: [(hidden, 0), (norm, 1), (out, 2), (eps, 4)],
                    constants: [(2048, 3)], groups: 1, threadsPerGroup: 128)
            }
        }
        try ctx.endBatch()
        let result = Data(bytes: hidden.contents(), count: hidden.length)
            + Data(bytes: out.contents(), count: out.length)
        if isFused { precondition(result == reference, "Mismatch at trial \(i)") }
        else { reference = result }
    }
}
print("Matched both buffers on 25 trials")

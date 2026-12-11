import Foundation
import MetalEngine

// Self-check + microbenchmark for the runtime-compiled Metal harness.
let ctx = try MetalContext()
print("device: \(ctx.device.name)")

// Streaming bandwidth ceiling: vector add reads 2 arrays and writes 1.
let streamCount = 1 << 22   // 4M floats = 16 MB per array
let streamSeconds = try VectorAdd.time(ctx, count: streamCount, repeats: 20)
let streamBytes = 3.0 * Double(streamCount) * 4
print(String(format: "stream (r+r+w) %.1f GB/s", streamBytes / streamSeconds / 1e9))

// Correctness gate before any timing.
let a = (0..<1_000_000).map { Float($0) * 0.25 }
let b = (0..<1_000_000).map { Float($0 % 13) }
let gpuAdd = try VectorAdd.gpu(ctx, a, b)
precondition(gpuAdd == VectorAdd.cpu(a, b), "vector_add mismatch")
print("vector_add: 1M elements match CPU reference")

let rows = 4096, cols = 4096
struct LCG {
    var state: UInt64
    mutating func next() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(Int32(truncatingIfNeeded: state >> 33)) / Float(Int32.max)
    }
}
var rng = LCG(state: 7)
let w = (0..<(rows * cols)).map { _ in rng.next() }
let x = (0..<cols).map { _ in rng.next() }
let gpuY = try GEMV.gpu(ctx, w, x, rows: rows, cols: cols)
let refY = GEMV.cpu(w, x, rows: rows, cols: cols)
let maxErr = zip(gpuY, refY).map { abs($0 - $1) }.max() ?? 0
let scale = refY.map { abs($0) }.max() ?? 1
print("gemv 4096x4096: max |gpu - cpu| = \(maxErr)")
precondition(maxErr <= 1e-3 * scale, "gemv mismatch: \(maxErr) vs scale \(scale)")

let repeats = 20
let seconds = try GEMV.time(ctx, w, x, rows: rows, cols: cols, repeats: repeats)
let gflops = 2.0 * Double(rows) * Double(cols) / seconds / 1e9
let gbs = Double(rows * cols * 4) / seconds / 1e9
print(String(format: "gemv 4096x4096: %.2f ms/dispatch, %.1f GFLOP/s, %.1f GB/s (weights)",
             seconds * 1e3, gflops, gbs))

// --- NVFP4 GEMV on a real weight from the local Ollama model ---
let model = try OllamaModel(name: "lfm3-omni:latest")
let w1 = try NVFP4Matrix.load(from: model, tensor: "model.language_model.layers.0.feed_forward.w1.weight")
print("nvfp4 w1: \(w1.rows)x\(w1.cols), \(w1.packed.count) packed words, \(w1.scales.count) scales, global \(w1.globalScale)")

var rngNV = LCG(state: 99)
let xNV = (0..<w1.cols).map { _ in rngNV.next() }
let yCPU = w1.matvecCPU(xNV)
let yGPU = try NVFP4GEMV.gpu(ctx, matrix: w1, x: xNV)
let nvErr = zip(yGPU, yCPU).map { abs($0 - $1) }.max() ?? 0
let nvScale = yCPU.map { abs($0) }.max() ?? 1
print(String(format: "nvfp4 gemv: max |gpu - cpu| = %.3g (scale %.3g)", nvErr, nvScale))
precondition(nvErr <= 1e-4 * nvScale, "nvfp4 gemv mismatch")

let nvRepeats = 50
let nvSeconds = try NVFP4GEMV.time(ctx, matrix: w1, x: xNV, repeats: nvRepeats)
let nvBytes = Double(w1.rows * w1.cols / 2 + w1.rows * w1.cols / 16)
print("nvfp4 gemv v0 \(w1.rows)x\(w1.cols): "
    + String(format: "%.3f ms/dispatch, %.1f GB/s", nvSeconds * 1e3, nvBytes / nvSeconds / 1e9))

let yTG = try NVFP4GEMV.gpuThreadgroup(ctx, matrix: w1, x: xNV)
let tgErr = zip(yTG, yCPU).map { abs($0 - $1) }.max() ?? 0
print(String(format: "nvfp4 gemv v1: max |gpu - cpu| = %.3g (scale %.3g)", tgErr, nvScale))
precondition(tgErr <= 1e-4 * nvScale, "nvfp4 gemv v1 mismatch")
let tgSeconds = try NVFP4GEMV.timeThreadgroup(ctx, matrix: w1, x: xNV, repeats: nvRepeats)
print("nvfp4 gemv v1 \(w1.rows)x\(w1.cols): "
    + String(format: "%.3f ms/dispatch, %.1f GB/s", tgSeconds * 1e3, nvBytes / tgSeconds / 1e9))

// Dispatch-overhead floor: tiny matrix, almost no data.
let tiny = try NVFP4Matrix.load(from: model, tensor: "model.language_model.layers.2.self_attn.gate_proj.weight")
let tinyX = (0..<tiny.cols).map { _ in rngNV.next() }
let tinySeconds = try NVFP4GEMV.timeThreadgroup(ctx, matrix: tiny, x: tinyX, repeats: 1000)
print(String(format: "tiny gemv %dx%d: %.2f us/dispatch", tiny.rows, tiny.cols, tinySeconds * 1e6))

// Size scaling of the threadgroup GEMV.
for (label, tensorName) in [
    ("k_proj", "model.language_model.layers.2.self_attn.k_proj.weight"),
    ("q_proj", "model.language_model.layers.2.self_attn.q_proj.weight"),
    ("w1", "model.language_model.layers.0.feed_forward.w1.weight"),
] {
    let m = try NVFP4Matrix.load(from: model, tensor: tensorName)
    let xv = (0..<m.cols).map { _ in rngNV.next() }
    let sec = try NVFP4GEMV.timeThreadgroup(ctx, matrix: m, x: xv, repeats: 200)
    let bytes = Double(m.rows * m.cols / 2 + m.rows * m.cols / 16)
    print(String(format: "%@ %dx%d: %.2f us, %.1f GB/s", label, m.rows, m.cols, sec * 1e6, bytes / sec / 1e9))
}

// Dependency chain: y feeds the next dispatch's x, so kernels cannot overlap.
for (label, tensorName) in [
    ("k_proj", "model.language_model.layers.2.self_attn.k_proj.weight"),
    ("q_proj", "model.language_model.layers.2.self_attn.q_proj.weight"),
] {
    let m = try NVFP4Matrix.load(from: model, tensor: tensorName)
    // Both buffers alternate as input and output. For a narrow projection
    // (e.g. 512 x 2048 K), feed the next step the result padded with zeros.
    let width = max(m.cols, m.rows)
    var seed = [Float](repeating: 0, count: width)
    for j in 0..<min(m.rows, m.cols) { seed[j] = rngNV.next() }
    guard let x0 = ctx.buffer(seed),
          let y0 = ctx.buffer([Float](repeating: 0, count: width)),
          let weights = ctx.buffer(m.packed),
          let scales = ctx.buffer(m.scales),
          let globalScale = ctx.buffer([m.globalScale]) else {
        throw MetalEngineError.commandBufferFailed
    }
    let pso = try ctx.pipeline("gemv_nvfp4_tg", in: "nvfp4_gemv")
    let n = 100
    try ctx.beginBatch()
    for i in 0..<n {
        let (src, dst) = i % 2 == 0 ? (x0, y0) : (y0, x0)
        _ = try ctx.runGroups(
            pso,
            buffers: [(weights, 0, 0), (scales, 0, 1), (globalScale, 0, 2), (src, 0, 3), (dst, 0, 4)],
            constants: [(UInt32(m.rows), 5), (UInt32(m.cols), 6)],
            groups: m.rows, threadsPerGroup: 128
        )
    }
    let chainSeconds = try ctx.endBatch()
    print(String(format: "%@ chained: %.2f us/dispatch", label, chainSeconds / Double(n) * 1e6))
}

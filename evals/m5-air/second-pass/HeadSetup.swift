import Foundation
import Metal

@testable import MetalEngine

// Offline screening only. Keep this outside the runtime. Read both GPU heads at
// the same final hidden state, then measure a generous upper limit on pruning.
let ctx = try MetalContext()
let model = try LFM3GPUModel(
  leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: ctx, quantizedHead: true)
let prompts = try JSONDecoder().decode(
  [[Int]].self, from: FileHandle.standardInput.readDataToEndOfFile())
let n = model.config.vocabSize
let d = model.config.hiddenSize
precondition(n == 128000 && d == 2048)
let bf = (model.embedding.contents() + model.embeddingOffset).assumingMemoryBound(to: UInt16.self)
let head = model.fastHead!
let weights = head.mppBuffers
let words = weights.packed.contents().assumingMemoryBound(to: UInt32.self)
let scales = weights.scales.contents().assumingMemoryBound(to: UInt8.self)
let global = Double(weights.global.contents().load(as: Float.self))
let sizes = [2048, 128, 32, 16]
var errors = sizes.map { [Float16](repeating: 0, count: n * (d / $0)) }
var norm = [Double](repeating: 0, count: n)
func upper(_ x: Double) -> Float16 {
  let y = Float16(x)
  return Double(y) < x ? y.nextUp : y
}
for i in 0..<n {
  var squared = [Double](repeating: 0, count: d / 16)
  for b in 0..<(d / 16) {
    let scale = global * Double(NVFP4Matrix.e4m3Table[Int(scales[i * d / 16 + b])])
    var sum = 0.0
    for j in 0..<16 {
      let idx = i * d + b * 16 + j
      let w = Double(NVFP4Matrix.bf16ToFloat(bf[idx]))
      let code = Int((words[idx / 8] >> (4 * (j % 8))) & 15)
      let delta = w - Double(NVFP4Matrix.e2m1[code]) * scale
      sum += delta * delta
      norm[i] += w * w
    }
    squared[b] = sum
  }
  norm[i] = sqrt(norm[i])
  for (h, size) in sizes.enumerated() {
    let width = size / 16
    let blocks = d / size
    for b in 0..<blocks {
      let sum = squared[(b * width)..<((b + 1) * width)].reduce(0, +)
      errors[h][i * blocks + b] = upper(sqrt(sum))
    }
  }
}
let q = ctx.device.makeBuffer(length: n * 4)!
let exact = ctx.device.makeBuffer(length: n * 4)!
let qp = q.contents().assumingMemoryBound(to: Float.self)
let ep = exact.contents().assumingMemoryBound(to: Float.self)
let excluded: Set<Int> = [124899, 125012, 125015, 125032]
let kernel = model.embeddingOffset.isMultiple(of: 16) ? "lm_head_bf16_tg" : "lm_head_bf16_tg_align8"
let projection = try ctx.pipeline(kernel, in: "lfm3_ops")
let u = Double(Float.ulpOfOne) / 2
let gamma = 2 * Double(d) * u / (1 - 2 * Double(d) * u)

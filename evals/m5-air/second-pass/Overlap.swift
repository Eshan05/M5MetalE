// Can the same pair of fully independent dispatches finish sooner if Metal
// is allowed to overlap them? Do not reuse any writable engine scratch.
import Foundation
import Metal

@testable import MetalEngine

let ctx = try MetalContext()
let model = try LFM3GPUModel(
  leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: ctx, quantizedHead: true)
let d = ctx.device
let queue = d.makeCommandQueue()!
precondition(d.supportsFamily(.apple10))
let text = try String(
  contentsOfFile: "Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift", encoding: .utf8)
let start = text.range(of: "let mppPrefillSource = \"\"\"")!.upperBound
let source = String(text[start..<text[start...].range(of: "\"\"\"")!.lowerBound])
let attention = try ctx.pipeline("attention_gqa4_q8", in: "lfm3_gqa")
let down = try ctx.pipeline("gemv_nvfp4_s1", in: "nvfp4_gemv")
let pack = try ctx.pipeline("cache_pack_q8", in: "lfm3_gqa")

@MainActor func buffer(_ n: Int) -> MTLBuffer {
  d.makeBuffer(length: n, options: .storageModeShared)!
}
var seed: UInt64 = 5723
@MainActor func random() -> Float {
  seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
  return Float(Int32(truncatingIfNeeded: seed >> 32)) * 0x1p-31
}
@MainActor func floats(_ n: Int) -> MTLBuffer {
  let b = buffer(n * 4)
  let x = b.contents().assumingMemoryBound(to: Float.self)
  for i in 0..<n { x[i] = random() }
  return b
}
@MainActor func packed() throws -> MTLBuffer {
  let b = buffer(32768 * 4 * 136)
  try ctx.runGroups(
    pack, buffers: [(floats(32768 * 4 * 128), 0), (b, 1)], constants: [(0, 2)], groups: 32768 * 4,
    threadsPerGroup: 32)
  return b
}

let q = floats(2048)
let k = try packed()
let v = try packed()
let hidden = floats(7680)
let modes = ["serialAB", "concurrentAB", "serialBA", "concurrentBA"]
print("prefill,peer,layer,round,mode,gpu_us,wall_us,thermal")
let reverse = CommandLine.arguments.contains("--reverse")
func schedule(_ values: [Int]) -> [Int] { reverse ? Array(values.reversed()) : values }
for m in schedule([128, 256, 512]) {
  let groups = m == 128 ? 2 : 4
  let tiles = m / 64
  let defs =
    "#define QUERY_ROWS 64\n#define TILE_COLUMNS 32\n#define BLOCK_K \(m == 128 ? 64:256)\n#define FUSE_SWIGLU\n"
  let opts = MTLCompileOptions()
  opts.languageVersion = .version4_0
  opts.mathMode = .safe
  let lib = try d.makeLibrary(source: defs + source, options: opts)
  let prefill = try d.makeComputePipelineState(function: lib.makeFunction(name: "proj_nvfp4")!)
  let input = buffer(m * 2048 * 2)
  let output = buffer(m * 7680 * 2)
  let a = input.contents().assumingMemoryBound(to: UInt16.self)
  for i in 0..<(m * 2048) { a[i] = UInt16(random().bitPattern >> 16) }
  for peer in schedule([0, 8192, 32768]) {
    let slices = peer / 512
    let other =
      peer == 0 ? [buffer(2048 * 4)] : [buffer(slices * 16 * 512), buffer(slices * 16 * 8)]
    let results = [output] + other
    for layer in schedule([0, 12, 23]) {
      let up = model.layers[layer].w1.mppBuffers
      let gate = model.layers[layer].w3.mppBuffers
      let w = model.layers[(layer + 7) % 24].w2.mppBuffers
      func trial(_ mode: Int) throws -> (Double, Double) {
        let before = DispatchTime.now().uptimeNanoseconds
        let cb = queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: mode % 2 == 1 ? .concurrent : .serial)!
        func launch(
          _ p: MTLComputePipelineState, _ bs: [MTLBuffer], _ cs: [Int], _ n: Int, _ width: Int
        ) {
          e.setComputePipelineState(p)
          for (j, b) in bs.enumerated() { e.setBuffer(b, offset: 0, index: j) }
          for (j, c) in cs.enumerated() {
            var u = UInt32(c)
            e.setBytes(&u, length: 4, index: j + bs.count)
          }
          e.dispatchThreadgroups(
            .init(width: n, height: 1, depth: 1),
            threadsPerThreadgroup: .init(width: width, height: 1, depth: 1))
        }
        func project() {
          for (j, b) in [gate.packed, gate.scales, gate.global].enumerated() {
            e.setBuffer(b, offset: 0, index: 10 + j)
          }
          launch(
            prefill, [up.packed, up.scales, up.global, input, output],
            [2048, 7680, tiles / groups, 0, tiles],
            tiles / groups * 240, groups * 32)
        }
        func decode() {
          if peer == 0 {
            launch(down, [w.packed, w.scales, w.global, hidden, other[0]], [2048, 7680], 256, 256)
          } else {
            launch(attention, [q, k, v] + other, [16, 4, 0, peer, 512], slices * 4, 128)
          }
        }
        if mode < 2 {
          project()
          decode()
        } else {
          decode()
          project()
        }
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let after = DispatchTime.now().uptimeNanoseconds
        if let err = cb.error { throw err }
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1e6, Double(after - before) * 0.001)
      }
      var reference = [Data]()
      for r in -3..<12 {
        for j in 0..<4 {
          let mode = r < 0 ? j : ((r % 2 == 0 ? j : 3 - j) + r / 2) % 4
          for b in results { memset(b.contents(), r < 0 && mode == 0 ? 0xff : 0x55, b.length) }
          let time = try trial(mode)
          if reference.isEmpty {
            reference = results.map { Data(bytes: $0.contents(), count: $0.length) }
          }
          for (i, b) in results.enumerated() {
            precondition(
              reference[i].withUnsafeBytes { memcmp($0.baseAddress!, b.contents(), b.length) == 0 })
          }
          if r >= 0 {
            print(
              m, peer, layer, r, modes[mode], time.0, time.1,
              ProcessInfo.processInfo.thermalState.rawValue, separator: ",")
          }
        }
      }
    }
  }
}

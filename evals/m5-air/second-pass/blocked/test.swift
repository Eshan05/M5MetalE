import Foundation
import Metal

let d = MTLCreateSystemDefaultDevice()!
let queue = d.makeCommandQueue()!
let names = ["base", "branch", "block2", "block4", "block8", "block16"]
let opt = MTLCompileOptions()
opt.mathMode = .safe
let libs = try names.map {
  try d.makeLibrary(source: String(contentsOfFile: $0 + ".metal", encoding: .utf8), options: opt)
}
let p = try libs.map {
  try d.makeComputePipelineState(function: $0.makeFunction(name: "attention_gqa4_q8")!)
}
let pack = try d.makeComputePipelineState(function: libs[0].makeFunction(name: "cache_pack_q8")!)
let rows = 32768 * 4
func mem(_ n: Int) -> MTLBuffer { d.makeBuffer(length: n, options: .storageModeShared)! }
let src = mem(rows * 512)
let q = mem(8192)
let k = mem(rows * 136)
let v = mem(rows * 136)
let out = mem(1024 * 512)
let st = mem(1024 * 8)
let second = CommandLine.arguments.contains("--second")
var seed: UInt64 = second ? 7_739_254 : 378511
func fill(_ b: MTLBuffer) {
  let x = b.contents().assumingMemoryBound(to: Float.self)
  for i in 0..<(b.length / 4) {
    seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    x[i] = Float(Int32(truncatingIfNeeded: seed >> 32)) * 0x1p-31 * Float(i % (second ? 4 : 7))
  }
}
func run(
  _ pipeline: MTLComputePipelineState, _ bs: [MTLBuffer], _ cs: [Int], _ groups: Int,
  _ threads: Int, _ reps: Int
) -> Double {
  let cb = queue.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipeline)
  for (i, b) in bs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  for (i, c) in cs.enumerated() {
    var x = UInt32(c)
    e.setBytes(&x, length: 4, index: bs.count + i)
  }
  for _ in 0..<reps {
    e.dispatchThreadgroups(
      MTLSize(width: groups, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
  }
  e.endEncoding()
  cb.commit()
  cb.waitUntilCompleted()
  precondition(cb.status == .completed)
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
fill(q)
for b in [k, v] {
  fill(src)
  _ = run(pack, [src, b], [0], rows, 32, 1)
}
print("positions,round,variant,us,maxAbs,neq,thermal")
let sizes = [4096, 8192, 16384, 32643, 32768]
for n in (second ? Array(sizes.reversed()) : sizes) {
  let tile = n >= 8192 ? 512 : 64
  let tiles = (n + tile - 1) / tile
  let bs = [q, k, v, out, st]
  let cs = [16, 4, 0, n, tile]
  var ref = [Float]()
  var errors = [String]()
  for i in p.indices {
    memset(out.contents(), 0xff, out.length)
    memset(st.contents(), 0xff, st.length)
    _ = run(p[i], bs, cs, tiles * 4, 128, 4)
    let result = [out, st].flatMap { b in
      Array(
        UnsafeBufferPointer(
          start: b.contents().assumingMemoryBound(to: Float.self),
          count: tiles * 16 * (b === out ? 128 : 2)))
    }
    if i == 0 { ref = result }
    var delta: Float = 0
    var neq = 0
    for j in ref.indices {
      precondition(result[j].isFinite)
      delta = max(delta, abs(ref[j] - result[j]))
      if ref[j].bitPattern != result[j].bitPattern { neq += 1 }
    }
    errors.append("\(delta),\(neq)")
  }
  for r in 0..<24 {
    for j in p.indices {
      let i = ((r % 2 == 0 ? j : 5 - j) + r / 2) % 6
      let t = run(p[i], bs, cs, tiles * 4, 128, n == 4096 ? 48 : 16)
      print(
        "\(n),\(r),\(names[i]),\(t),\(errors[i]),\(ProcessInfo.processInfo.thermalState.rawValue)")
    }
  }
}

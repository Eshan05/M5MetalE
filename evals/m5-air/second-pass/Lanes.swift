// A SIMD group's four query heads can compute their softmax factors in
// parallel. Keep the original load, reduction, vector update and split.
import Foundation
import Metal

let d = MTLCreateSystemDefaultDevice()!
let queue = d.makeCommandQueue()!
precondition(d.supportsFamily(.apple10))
let source = try String(
  contentsOfFile: "Sources/MetalEngine/Shaders/lfm3_gqa.metal", encoding: .utf8)
func distributed(_ scalarState: Bool) -> String {
  let start = source.range(
    of: "        for (uint i = 0; i < Share; ++i) {\n            float score")!.lowerBound
  let end = source.range(of: "\n    }\n    for (uint i", range: start..<source.endIndex)!.lowerBound
  let inner = """
        const uint head = lane & 3;
        float scores[4];
        for (uint i=0; i<4; ++i) scores[i] = simd_sum(dot(q[i], k));
        float s = scores[head];
        float m = \(scalarState ? "runningMax" : "maximum[head]");
        float decay = exp(-abs(s-m));
        float2 factors = s > m ? float2(decay,1.f) : float2(1.f,decay);
        \(scalarState ? "runningMax=max(m,s); runningSum=runningSum*factors.x+factors.y;" : "")
        for (uint i=0; i<4; ++i) {
            float2 pair = simd_broadcast(factors, ushort(i));
            cumulative[i] = cumulative[i]*pair.x + v*pair.y;
            \(scalarState ? "" : "sum[i]=sum[i]*pair.x+pair.y; maximum[i]=max(maximum[i],scores[i]);")
        }
    """
  var shader = String(source[..<start]) + inner + String(source[end...])
  shader = shader.components(separatedBy: "\n").filter {
    !$0.hasPrefix("ENTRY(") || $0.contains("attention_gqa4_q8")
  }.joined(separator: "\n")
  if scalarState {
    shader = shader.replacingOccurrences(
      of: "for (uint token = base",
      with: "float runningMax=-INFINITY, runningSum=0; for (uint token = base"
    )
    .replacingOccurrences(
      of: "numerators[(i * 4 + warp)",
      with: """
        maximum[i]=simd_broadcast(runningMax, ushort(i));
        sum[i]=simd_broadcast(runningSum, ushort(i));
        numerators[(i * 4 + warp)
        """)
  }
  return shader
}
let names = ["current", "factors", "state"]
let opt = MTLCompileOptions()
opt.mathMode = .safe
let libs = try [source, distributed(false), distributed(true)].map {
  try d.makeLibrary(source: $0, options: opt)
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
let lengths = [257, 513, 4096, 8191, 8192, 16384, 32643, 32768]
for n in second ? Array(lengths.reversed()) : lengths {
  let tile = n >= 8192 ? 512 : (n <= 4096 ? 64 : 256)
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
      precondition(result[j].isFinite || result[j] == -.infinity && ref[j] == -.infinity)
      if result[j] != ref[j] { delta = max(delta, abs(ref[j] - result[j])) }
      if ref[j].bitPattern != result[j].bitPattern { neq += 1 }
    }
    errors.append("\(delta),\(neq)")
  }
  for r in 0..<24 {
    for j in p.indices {
      let i = ((r % 2 == 0 ? j : 2 - j) + r / 2) % 3
      let t = run(p[i], bs, cs, tiles * 4, 128, n <= 4096 ? 48 : 16)
      print(
        "\(n),\(r),\(names[i]),\(t),\(errors[i]),\(ProcessInfo.processInfo.thermalState.rawValue)")
    }
  }
}

// Concatenate with the HeadSetup.swift in a scratch copy. Two exact
// BF16 launches use the production dot product and original reduction tree.
let source = try ctx.shaderSource("lfm3_ops")
let begin = source.range(of: "kernel void " + kernel + "(")!.lowerBound
let dot = String(source[begin..<source[begin...].range(of: "\n}")!.upperBound])
@MainActor func derived(_ name: String, _ bindings: String, _ body: String) throws -> MTLComputePipelineState {
  let code = dot.replacingOccurrences(of: "kernel void " + kernel, with: "kernel void " + name)
    .replacingOccurrences(of: "constant uint &hidden", with: bindings + "constant uint &hidden")
    .replacingOccurrences(of: "const uint per = hidden", with: body + "\n const uint per = hidden")
  let options = MTLCompileOptions()
  options.mathMode = .safe
  let library = try ctx.device.makeLibrary(
    source: "#include <metal_stdlib>\nusing namespace metal;\n" + code, options: options)
  return try ctx.device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}
let seed = try derived(
  "seed", "device const float2 *winner [[buffer(4)]], ", "row = uint(winner[0].y);")
let filtered = try derived(
  "filtered",
  """
  device const float2 *winner [[buffer(4)]], device const float *approx [[buffer(5)]],
  device const half *radius [[buffer(6)]], device const float *scale [[buffer(7)]],
  device const float *threshold [[buffer(8)]],
  """,
  """
  if (approx[row] + float(radius[row])*scale[0] < threshold[uint(winner[0].y)]) {
      if (tid == 0) logits[row] = -INFINITY;
      return;
  }
  """)
let normSource = """
  #include <metal_stdlib>
  using namespace metal;
  kernel void inputNorm(device const float *x [[buffer(0)]],device float *scale [[buffer(1)]],
                        uint lane [[thread_index_in_simdgroup]]) {
      float sum=0;
      for (uint i=lane; i<2048; i+=32) sum+=x[i]*x[i];
      float value = sqrt(simd_sum(sum));
      if (lane==0) scale[0] = value*1.0001f;
  }
  """
let normLib = try ctx.device.makeLibrary(source: normSource, options: nil)
let normKernel = try ctx.device.makeComputePipelineState(
  function: normLib.makeFunction(name: "inputNorm")!)
let radius = ctx.buffer(
  (0..<n).map { i in
    let e = Double(errors[0][i])
    return upper(e + gamma * (2 * norm[i] + e))
  })!
@MainActor func buf(_ count: Int) -> MTLBuffer { ctx.device.makeBuffer(length: count * 4)! }
let scale = buf(1)
let threshold = buf(n)
let filteredLogits = buf(n)
let seedID = buf(2)
let result = buf(2)
let banned = ctx.buffer(excluded.sorted().map(UInt32.init))!
let tileCount = (n + 1023) / 1024
let tiles = buf(tileCount * 2)
let pass1 = try ctx.pipeline("argmax_logit_tiles", in: "lfm3_ops")
let pass2 = try ctx.pipeline("argmax_reduce_tiles", in: "lfm3_ops")
@MainActor func argmax(_ logits: MTLBuffer, _ out: MTLBuffer) throws {
  try ctx.runGroups(
    pass1, buffers: [(logits, 0), (tiles, 1), (banned, 3)], constants: [(UInt32(n), 2), (4, 4)],
    groups: tileCount, threadsPerGroup: 128)
  try ctx.runGroups(
    pass2, buffers: [(tiles, 0), (out, 1)], constants: [(UInt32(tileCount), 2)], groups: 1,
    threadsPerGroup: 1)
}
@MainActor func run(_ xb: MTLBuffer, _ mode: Int) throws -> (Double, Double, Int, UInt32) {
  let start = DispatchTime.now().uptimeNanoseconds
  try ctx.beginBatch()
  @MainActor func score(
    _ p: MTLComputePipelineState, _ out: MTLBuffer, _ extra: [(MTLBuffer, Int, Int)], _ groups: Int
  ) throws {
    try ctx.runGroups(
      p, buffers: [(model.embedding, model.embeddingOffset, 0), (xb, 0, 1), (out, 0, 2)] + extra,
      constants: [(UInt32(d), 3)], groups: groups, threadsPerGroup: 128)
  }
  switch mode {
  case 0:
    try score(projection, exact, [], n)
    try argmax(exact, result)
  case 1:
    try head.run(ctx, x: xb, y: q)
    try argmax(q, result)
  default:
    try head.run(ctx, x: xb, y: q)
    try ctx.runGroups(normKernel, buffers: [(xb, 0), (scale, 1)], groups: 1, threadsPerGroup: 32)
    try argmax(q, seedID)
    try score(seed, threshold, [(seedID, 0, 4)], 1)
    try score(
      filtered, filteredLogits,
      [(seedID, 0, 4), (q, 0, 5), (radius, 0, 6), (scale, 0, 7), (threshold, 0, 8)], n)
    try argmax(filteredLogits, result)
  }
  let gpu = try ctx.endBatch()
  let res = result.contents().assumingMemoryBound(to: Float.self)
  return (
    gpu * 1e3, Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6, Int(res[1]),
    res[0].bitPattern
  )
}
print("fixture,step,round,order,mode,gpu_ms,wall_ms,id,score_bits,candidates,thermal")
for (p, ids) in prompts.enumerated() {
  let length = [64, 127, 256, 512][p % 4]
  let session = try LFM3Session(engine: model, maxContext: length + 8, fullAttentionCache: .int8)
  var input = Array(ids.prefix(length))
  for t in 0..<8 {
    let x = try model.speechHidden(input, session: session)
    let xb = ctx.buffer(x)!
    let ref = try run(xb, 0)
    input = [ref.2]
    for round in -1..<6 {
      for j in 0..<3 {
        let mode = round < 0 ? j : ((round % 2 == 0 ? j : 2 - j) + round / 2) % 3
        let value = try run(xb, mode)
        if mode != 1 { precondition(value.2 == ref.2 && value.3 == ref.3) }
        if round < 0 { continue }
        var count = 0
        if mode == 2 {
          let scores = filteredLogits.contents().assumingMemoryBound(to: Float.self)
          for i in 0..<n where scores[i].isFinite {
            precondition(scores[i].bitPattern == ep[i].bitPattern)
            count += 1
          }
        }
        print(
          p, t, round, j, mode, value.0, value.1, value.2, value.3, count,
          ProcessInfo.processInfo.thermalState.rawValue, separator: ",")
      }
    }
  }
}

print(
  "fixture,length,step,block,fast_id,bf16_id,survivors,oracle_optimistic,padded_survivors,missed_winner,max_excess"
)
for (p, ids) in prompts.enumerated() {
  let length = [64, 127, 256, 512][p % 4]
  let session = try LFM3Session(engine: model, maxContext: length + 8, fullAttentionCache: .int8)
  var input = Array(ids.prefix(length))
  for t in 0..<8 {
    let x = try model.speechHidden(input, session: session)
    let xb = ctx.buffer(x)!
    try head.run(ctx, x: xb, y: q)
    try ctx.runGroups(
      projection,
      buffers: [(model.embedding, model.embeddingOffset, 0), (xb, 0, 1), (exact, 0, 2)],
      constants: [(UInt32(d), 3)], groups: n, threadsPerGroup: 128)
    var best = 0
    var winner = 0
    for i in 0..<n where !excluded.contains(i) {
      precondition(ep[i].isFinite && qp[i].isFinite)
      if qp[i] > qp[best] { best = i }
      if ep[i] > ep[winner] { winner = i }
    }
    input = [winner]
    let xNorm = sqrt(x.reduce(0.0) { $0 + Double($1) * Double($1) })
    for (h, size) in sizes.enumerated() {
      let blocks = d / size
      let xs = (0..<blocks).map { b in
        sqrt(x[(b * size)..<((b + 1) * size)].reduce(0.0) { $0 + Double($1) * Double($1) })
      }
      var candidates = 0
      var optimistic = 0
      var padded = 0
      var missed = 0
      var excess = -Double.infinity
      let residuals = errors[h]
      for i in 0..<n where !excluded.contains(i) {
        var bound = 0.0
        for b in 0..<blocks { bound += xs[b] * Double(residuals[i * blocks + b]) }
        let hi = Double(qp[i]) + bound
        // Sensitivity check for FP32 roundoff, not a proof for Metal math.
        let margin = gamma * (2 * norm[i] + Double(errors[0][i])) * xNorm
        if hi >= Double(ep[best]) { candidates += 1 }
        if hi >= Double(ep[winner]) { optimistic += 1 }
        if hi + margin >= Double(ep[best]) { padded += 1 } else if i == winner { missed += 1 }
        excess = max(excess, abs(Double(ep[i]) - Double(qp[i])) - bound)
      }
      print(
        p, length, t, size, best, winner, candidates, optimistic, padded, missed, excess,
        separator: ",")
    }
  }
}

import Foundation
import Metal

@testable import MetalEngine

struct Case: Decodable {
  let name: String
  let prefix, nextTurn: [Int]
}
let blocked: [UInt32] = [124899, 125012, 125015, 125032]
let stop: Set<Int> = [124900, 125014]

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }
func peakMB() -> Double {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / 4)
  let status = withUnsafeMutablePointer(to: &info) { ptr in
    ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
    }
  }
  return status == KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak) / 1e6 : -1
}

// Within-request lookup only. Index previous endings by a reverse rolling hash.
// A collision can propose a bad draft but never bypasses target verification.
struct Lookup {
  var ids: [Int] = []
  var index: [UInt64: Int] = [:]
  mutating func append(_ token: Int) {
    var hash: UInt64 = 1
    for k in 1..<min(ids.count + 1, 9) {
      hash = hash &* 131071 &+ UInt64(ids[ids.count - k])
      if k >= 2 { index[hash] = ids.count }
    }
    ids.append(token)
  }
  func proposal(minimum: Int, cap: Int) -> [Int] {
    var hash: UInt64 = 1
    var match: Int?
    for k in 1..<min(ids.count + 1, 9) {
      hash = hash &* 131071 &+ UInt64(ids[ids.count - k])
      if k >= minimum, let pos = index[hash] { match = pos }
    }
    guard let pos = match else { return [] }
    return Array(ids[pos...].prefix(cap))
  }
}

struct Stats: Codable {
  var ids: [Int] = [], ms: [Double] = []
  var proposals = 0, accepted = 0, trials = 0, serial = 0
  var verifyMS = 0.0, elapsed = 0.0, setupMS = 0.0
  var peak = 0.0, thermal = 0
  var name: String, mode: String, round: Int, length: Int
}

enum Jump: Error { case verify }

func generate(
  _ engine: LFM3GPUModel, _ session: LFM3Session, _ prompt: [Int],
  _ trail: [Int: MTLBuffer], mode: String, limit: Int, name: String, round: Int
) throws -> Stats {
  let start = now()
  var result = Stats(name: name, mode: mode, round: round, length: prompt.count)
  var lookup = Lookup()
  precondition(["serial", "jacobi", "suffix", "adaptive"].contains(mode))
  let jacobi = mode == "jacobi"
  let adaptive = mode == "adaptive"
  let enabled = mode != "serial"
  if enabled {
    lookup.ids.reserveCapacity(prompt.count + limit)
    lookup.index.reserveCapacity(prompt.count * 4)
    for id in prompt { lookup.append(id) }
  }
  result.setupMS = (now() - start) * 1000
  var previous = prompt.last!
  var draft: [Int] = []
  var misses = 0
  func plan(_ stale: [Int] = []) {
    let left = limit - result.ids.count
    guard enabled, left > 1, !stop.contains(previous) else {
      draft = []
      return
    }
    let cap = min(left - 1, 3)
    draft = lookup.proposal(minimum: adaptive ? min(6, 3 + misses) : 2, cap: cap)
    if jacobi {
      // One causal Jacobi block. Reuse predictions beyond a mismatch as
      // guesses only, filling unknown positions with the last input.
      while draft.count < cap {
        draft.append(draft.count < stale.count ? stale[draft.count] : previous)
      }
    }
  }
  func emit(_ token: Int) {
    result.ms.append((now() - start) * 1000)
    result.ids.append(token)
    previous = token
    if enabled { lookup.append(token) }
  }
  plan()
  while result.ids.count < limit {
    if draft.isEmpty {
      do {
        try engine.decodePrepared(
          from: previous, session: session, limit: limit - result.ids.count,
          suppressing: blocked, stop: stop
        ) { token in
          emit(token)
          result.serial += 1
          if enabled {
            plan()
            if !draft.isEmpty { throw Jump.verify }
          }
        }
        break
      } catch Jump.verify { continue }
    }
    let a = now()
    let inputs = [previous] + draft
    precondition(session.position + inputs.count <= session.maxContext)
    let predicted = try engine.decodeStep(
      inputs, sessions: Array(repeating: session, count: inputs.count),
      suppressing: blocked, trail: trail)
    var count = 1
    while count < predicted.count && !stop.contains(predicted[count - 1])
      && predicted[count - 1] == inputs[count]
    {
      count += 1
    }
    // K/V rows beyond position are invisible and overwritten before reuse.
    // Sliding ring has at least one whole spare window. Restore each
    // convolution to exactly the state after the consumed inputs.
    for (i, b) in trail {
      let dest = session.convHistory[i]!
      memcpy(dest.contents(), b.contents() + count * engine.config.hiddenSize * 4, dest.length)
    }
    session.position += count
    result.verifyMS += (now() - a) * 1000
    result.proposals += draft.count
    result.accepted += count - 1
    result.trials += 1
    misses = count == 1 ? min(3, misses + 1) : 0
    for id in predicted.prefix(count) { emit(id) }
    if stop.contains(previous) { break }
    plan(jacobi ? Array(predicted.dropFirst(count)) : [])
  }
  result.elapsed = now() - start
  result.thermal = ProcessInfo.processInfo.thermalState.rawValue
  result.peak = peakMB()
  precondition(result.ids.count == result.serial + result.trials + result.accepted)
  precondition(session.length == prompt.count - 1 + result.ids.count)
  return result
}

func run(_ engine: LFM3GPUModel, _ item: Case, limit: Int, rounds: Int, modes: [String]) throws {
  let prompt = item.prefix + item.nextTurn
  let s = try LFM3Session(engine: engine, maxContext: 32768, fullAttentionCache: .int8)
  precondition(
    engine.config.numHeads == 16 && engine.config.numKVHeads == 4 && engine.config.headDim == 128
      && engine.config.hiddenSize == 2048 && engine.config.slidingWindow == 256
      && engine.config.convLCache == 7)
  precondition(
    engine.ctx.device.supportsFamily(.apple10) && s.slidingCacheMask != .max
      && Int(s.slidingCacheMask) + 1 >= engine.config.slidingWindow + 4)
  _ = try engine.forward(
    tokenIDs: Array(prompt.dropLast()), session: s, argmaxOnly: true, suppressing: blocked)
  let cached = s.length
  precondition(cached == prompt.count - 1 && cached + limit <= s.maxContext)
  var rolling = s.convHistory.compactMap { $0 }
  for (i, l) in engine.layers.enumerated() where l.type == "sliding_attention" {
    rolling += [s.kCache[i]!, s.vCache[i]!]
  }
  let saved = rolling.map { ($0, Data(bytes: $0.contents(), count: $0.length)) }
  var baseline: [Int]?
  var trail: [Int: MTLBuffer] = [:]
  for round in -1..<rounds {
    let k = max(0, round / 2) % modes.count
    let order = Array(modes[k...]) + Array(modes[..<k])
    for mode in (round >= 0 && round % 2 == 1 ? Array(order.reversed()) : order) {
      if mode != "serial" && trail.isEmpty {
        for (i, b) in s.convHistory.enumerated() {
          if let b {
            trail[i] = engine.ctx.device.makeBuffer(
              length: b.length + 4 * engine.config.hiddenSize * 4)!
          }
        }
      }
      for (b, data) in saved {
        data.copyBytes(to: b.contents().assumingMemoryBound(to: UInt8.self), count: data.count)
      }
      s.position = cached
      if CommandLine.arguments.contains("--meter") {
        print("begin")
        fflush(nil)
        precondition(readLine() == "go")
      }
      let r = try generate(
        engine, s, prompt, trail, mode: mode, limit: limit, name: item.name, round: round)
      print(String(decoding: try JSONEncoder().encode(r), as: UTF8.self))
      fflush(nil)
      if baseline == nil {
        precondition(mode == "serial" || modes.count == 1)
        baseline = r.ids
      }
      if r.ids != baseline {
        let shared = zip(r.ids, baseline!).prefix(while: ==).count
        fatalError("Mismatch in \(item.name) \(mode) after \(shared) tokens")
      }
    }
  }
}

let args = CommandLine.arguments
let cases = try JSONDecoder().decode(
  [Case].self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
let gpu = try MetalContext(projectionLayout: .fourRows)
let engine = try LFM3GPUModel(
  leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: gpu, quantizedHead: true)
for i in args[2].split(separator: ",") {
  try run(
    engine, cases[Int(i)!], limit: Int(args[3])!, rounds: Int(args[4])!,
    modes: args[5].split(separator: ",").map(String.init))
}

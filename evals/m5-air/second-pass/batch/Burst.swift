import Foundation

@testable import MetalEngine

let prompts = try JSONDecoder().decode(
  [[Int]].self, from: FileHandle.standardInput.readDataToEndOfFile())
let model = try LFM3GPUModel(
  leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: MetalContext(), quantizedHead: true)
let blocked: [UInt32] = [124899, 125012, 125015, 125032]
let rounds = Int(CommandLine.arguments[1])!

// Include prompt admission, natural stops, queue refill and row removal.
@MainActor func measure(_ kind: String, _ lens: [Int], _ limits: [Int]) throws {
  var reference = [[Int]]()
  for round in -1..<rounds {
    for order in 0...1 {
      model.experiment = (round + order).isMultiple(of: 2)
      let scheduler = try ContinuousBatch(
        model: model, precision: .int8, groupShortPrompts: true, suppressing: blocked)
      var ids = Array(repeating: [Int](), count: lens.count)
      var times = Array(repeating: [UInt64](), count: lens.count)
      var active: [Int] = []
      var finished = Set<Int>()
      let start = DispatchTime.now().uptimeNanoseconds
      for i in lens.indices {
        try scheduler.submit(id: i, prompt: Array(prompts[i % 4].prefix(lens[i])), limit: limits[i])
      }
      while !scheduler.isEmpty {
        if kind == "refill" && active.count == 9 { scheduler.cancel(id: 1) }
        active.append(scheduler.activeCount)
        let events = try scheduler.step()
        let t = DispatchTime.now().uptimeNanoseconds - start
        for e in events {
          precondition(!finished.contains(e.id))
          if let token = e.token {
            ids[e.id].append(token)
            times[e.id].append(t)
          }
          if e.finished { finished.insert(e.id) }
        }
      }
      let elapsed = DispatchTime.now().uptimeNanoseconds - start
      if kind == "refill" { precondition(!finished.contains(1) && ids[1].count == 8) }
      precondition(finished.count == lens.count - (kind == "refill" ? 1 : 0))
      if reference.isEmpty { reference = ids }
      precondition(ids == reference)
      let r: [String: Any] = [
        "kind": kind, "lengths": lens, "limits": limits, "round": round,
        "order": order, "variant": model.experiment ? "batch" : "control", "active": active,
        "tokens": ids, "ns": times, "elapsed": elapsed,
        "thermal": ProcessInfo.processInfo.thermalState.rawValue,
      ]
      let data = try JSONSerialization.data(withJSONObject: r, options: [.sortedKeys])
      FileHandle.standardOutput.write(data + Data([10]))
    }
  }
}
try measure("short", [32, 39, 51, 61], [128, 128, 128, 128])
try measure("refill", [289, 333, 511, 517, 105, 257], [64, 56, 26, 60, 45, 21])

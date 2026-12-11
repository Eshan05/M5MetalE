import Foundation
import Metal

@testable import MetalEngine

struct Case: Decodable {
  let name: String
  let prefix: [Int]
  let nextTurn: [Int]
  let limit: Int
}
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }
func peakMB() -> Double {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(
    MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
  let status = withUnsafeMutablePointer(to: &info) { ptr in
    ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
    }
  }
  return status == KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak) / 1e6 : -1
}
let engine = try MetalContext()
let model = try LFM3GPUModel(
  leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: engine, quantizedHead: true)
let blocked: [UInt32] = [124899, 125012, 125015, 125032]
let args = CommandLine.arguments
let cases = try JSONDecoder().decode(
  [Case].self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
let json = JSONEncoder()
func log(_ msg: String) { FileHandle.standardError.write(Data((msg + "\n").utf8)) }
func emit<T: Encodable>(_ value: T) throws {
  print(String(decoding: try json.encode(value), as: UTF8.self))
  fflush(nil)
}
log(model.layers.map { $0.type }.joined(separator: ","))
@MainActor func run(_ test: Case) throws {
  engine.traceMode = "plain"
  engine.traceTarget = -1
  engine.samples = []
  let s = try LFM3Session(engine: model, maxContext: 32768, fullAttentionCache: .int8)
  let prompt = test.prefix + test.nextTurn
  let last = prompt.last!
  let a = now()
  _ = try model.forward(
    tokenIDs: Array(prompt.dropLast()), session: s, argmaxOnly: true, suppressing: blocked)
  let cached = s.length
  precondition(cached + 1 == prompt.count && cached + test.limit <= s.maxContext)
  log("\(test.name) cached \(cached), prefill \(now()-a)")
  var rolling = s.convHistory.compactMap { $0 }
  for (i, l) in model.layers.enumerated() where l.type == "sliding_attention" {
    rolling += [s.kCache[i]!, s.vCache[i]!]
  }
  let saved = rolling.map { ($0, Data(bytes: $0.contents(), count: $0.length)) }
  var reference = [Int]()
  let modes = ["plain", "whole", "split"]
  for round in -1..<Int(args[2])! {
    let k = round < 0 ? 0 : (round / 2) % modes.count
    let rotate = Array(modes[k...]) + Array(modes[..<k])
    for mode in round > 0 && round % 2 == 1 ? Array(rotate.reversed()) : rotate {
      for (buf, copy) in saved {
        copy.copyBytes(to: buf.contents().assumingMemoryBound(to: UInt8.self), count: copy.count)
      }
      s.position = cached
      engine.traceMode = mode
      engine.traceOffset = max(0, round) * 11
      engine.traceStep = -1
      engine.samples = []
      var generated = [Int]()
      var times = [Double]()
      let clock = engine.device.sampleTimestamps()
      let start = now()
      try model.decodePrepared(
        from: last, session: s, limit: test.limit, suppressing: blocked, stop: [124900, 125014]
      ) { token in
        times.append(now() - start)
        generated.append(token)
      }
      let elapsed = now() - start
      let end = engine.device.sampleTimestamps()
      let ratio = Double(end.cpu - clock.cpu) / Double(end.gpu - clock.gpu)
      engine.samples.removeAll { $0.step >= generated.count }
      let dt = try engine.traceResults()
      try emit(
        Row(
          name: test.name, context: prompt.count, mode: mode, round: round, generated: generated,
          time: elapsed, gpu: model.lastGPUSeconds,
          thermal: ProcessInfo.processInfo.thermalState.rawValue, peak: peakMB(),
          labels: engine.samples, us: dt, clockRatio: ratio, tokenTimes: times))
      if reference.isEmpty { reference = generated }
      precondition(
        reference == generated && s.length == cached + generated.count && abs(ratio - 1) < 0.001)
      log(
        "\(test.name) \(prompt.count) \(mode) \(round) \(generated.count) tokens \(elapsed) s, \(dt.count) samples, \(dt.filter{$0<0}.count) invalid"
      )
    }
  }
}
struct Row: Encodable {
  let name: String, context: Int, mode: String, round: Int, generated: [Int], time: Double,
    gpu: Double, thermal: Int, peak: Double, labels: [MetalContext.Sample], us: [Double],
    clockRatio: Double, tokenTimes: [Double]
}
try engine.setupTrace()
precondition(model.layers.count == 24)
for test in cases.prefix(Int(args[3])!) { try run(test) }

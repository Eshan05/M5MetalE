import Darwin
import Foundation
import MetalEngine

struct Seeded: RandomNumberGenerator {
  var seed: UInt64
  mutating func next() -> UInt64 {
    seed &+= 0x9e37_79b9_7f4a_7c15
    var value = seed
    value = (value ^ (value >> 30)) &* 0xbf58_476d_1ce4_e5b9
    value = (value ^ (value >> 27)) &* 0x94d0_49bb_1331_11eb
    return value ^ (value >> 31)
  }
}
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }
let store = try OllamaModel(name: "lfm3-omni:latest")
let tok = try SpeechPrompt(store: store)
let engine = try LFM3Speech(store: store, ctx: MetalContext(), depthMode: .tensorOps)
private func peakMB() -> Double {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(
    MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
  let status = withUnsafeMutablePointer(to: &info) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
    }
  }
  precondition(status == KERN_SUCCESS && info.ledger_phys_footprint_peak > 0)
  return Double(info.ledger_phys_footprint_peak) / 1e6
}
let stdout = FileHandle.standardOutput
func sendSize(_ n: Int) throws {
  var length = UInt32(n).littleEndian
  try withUnsafeBytes(of: &length) { try stdout.write(contentsOf: Data($0)) }
}
print("ready")
fflush(nil)
while let line = readLine() {
  let fields = line.split(separator: "\t", maxSplits: 1)
  var rng = Seeded(seed: UInt64(fields[0])!)
  let start = now()
  var ids = try tok.english(String(fields[1]))
  let systemEnd = ids.firstIndex(of: 124900)!
  let last = ids.lastIndex(of: 124900)!
  let userCount = last - (systemEnd + 5)
  precondition(userCount > 0 && userCount <= 80)
  let label = try tok.english(" American English")
  let l = label.firstIndex(of: 124900)! + 5
  let r = label.lastIndex(of: 124900)!
  precondition(label[l..<r].count == 2 && ids[systemEnd - 2] == label[r - 1])
  // Blocks 8 and 9 changed the voice prompt and generation budget together.
  let followUp = CommandLine.arguments.contains("--follow-up")
  if followUp { ids.insert(label[l], at: systemEnd - 2) }
  // Match continuous --speak-gpu for protocol v4. Preserve both historical probes.
  let runtimeBudget = CommandLine.arguments.contains("--runtime-budget")
  precondition(!runtimeBudget || !followUp)
  let budget = runtimeBudget ? min(1600, 64 + ids.count * 8) : (followUp ? 25 + 10 * userCount : 480)
  var first = 0.0
  var samples = 0
  var clipped = 0
  var failure = ""
  do {
    try engine.generate(prompt: ids, maxFrames: budget, rng: &rng) { chunk in
      if samples == 0 { first = now() - start }
      let pcm = chunk.map { x -> Int16 in
        if abs(x) >= 1 { clipped += 1 }
        return Int16((min(1, max(-1, x)) * 32767).rounded()).littleEndian
      }
      samples += pcm.count
      try sendSize(pcm.count * 2)
      try pcm.withUnsafeBytes { try stdout.write(contentsOf: Data($0)) }
    }
  } catch { failure = String(describing: error) }
  let end = now()
  try sendSize(0)
  let stats: [String: Any] = [
    "first": first, "total": end - start, "samples": samples, "clipped": clipped,
    "failure": failure,
    "userTokens": userCount, "budget": budget,
    "thermal": ProcessInfo.processInfo.thermalState.rawValue, "peakMB": peakMB(),
    "prompt_tokens": ids.count,
  ]
  print(String(decoding: try JSONSerialization.data(withJSONObject: stats), as: UTF8.self))
  fflush(nil)
}

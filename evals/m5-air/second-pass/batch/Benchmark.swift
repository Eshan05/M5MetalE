import CryptoKit
import Foundation
import Metal

@testable import MetalEngine

let prompts = try JSONDecoder().decode(
  [[Int]].self, from: FileHandle.standardInput.readDataToEndOfFile())
let model = try LFM3GPUModel(
  leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: MetalContext(), quantizedHead: true)
let blocked: [UInt32] = [124899, 125012, 125015, 125032]
let shapes = [
  [128, 128, 128, 128], [113, 251, 1017, 2049], [512, 1024, 2048, 4081], [4080, 8190],
  [249, 1023, 4095], [4096, 4096, 4096, 4096], [32640, 4096, 8192, 1023],
]
let rounds = Int(CommandLine.arguments[1])!
let steps = Int(CommandLine.arguments[2])!
let chosen = CommandLine.arguments.dropFirst(3).filter { $0 != "--full-only" }.map { Int($0)! }
struct Region {
  let buffer: MTLBuffer
  let offset: Int
  let bytes: Data
  init(_ b: MTLBuffer, from offset: Int = 0) {
    self.buffer = b
    self.offset = offset
    bytes = Data(bytes: b.contents() + offset, count: b.length - offset)
  }
  func restore() {
    bytes.copyBytes(
      to: (buffer.contents() + offset).assumingMemoryBound(to: UInt8.self), count: bytes.count)
  }
  func hash(_ h: inout SHA256) {
    h.update(
      bufferPointer: UnsafeRawBufferPointer(start: buffer.contents() + offset, count: bytes.count))
  }
}
@MainActor func run(_ shape: Int) throws {
  let lengths = shapes[shape]
  var rows: [LFM3Session] = []
  var initial: [Int] = []
  var regions: [Region] = []
  for (i, n) in lengths.enumerated() {
    let row = try LFM3Session(engine: model, maxContext: n + steps, fullAttentionCache: .int8)
    let r = try model.forward(
      tokenIDs: Array(prompts[i].prefix(n)), session: row, argmaxOnly: true, suppressing: blocked)
    initial.append(Int(r[0]))
    rows.append(row)
    for (l, layer) in model.layers.enumerated() {
      if let c = row.convHistory[l] {
        regions.append(Region(c))
        continue
      }
      // Include every page the run may append to, even if partly filled.
      let first = layer.type == "full_attention" ? (n / 4) * 16 * 136 : 0
      regions.append(Region(row.kCache[l]!, from: first))
      regions.append(Region(row.vCache[l]!, from: first))
    }
  }
  var control: [Int] = []
  var reference = ""
  for pair in -1..<rounds {
    for arm in 0...1 {
      model.experiment = (pair + arm + shape).isMultiple(of: 2)
      for r in regions { r.restore() }
      for i in rows.indices { rows[i].position = lengths[i] }
      var inputs = initial
      var ids: [Int] = []
      var ns: [UInt64] = []
      ns.reserveCapacity(steps)
      ids.reserveCapacity(steps * rows.count)
      var t = DispatchTime.now().uptimeNanoseconds
      for _ in 0..<steps {
        inputs = try model.decodeStep(inputs, sessions: rows, suppressing: blocked)
        let next = DispatchTime.now().uptimeNanoseconds
        ns.append(next - t)
        t = next
        ids.append(contentsOf: inputs)
      }
      var hash = SHA256()
      for r in regions { r.hash(&hash) }
      let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
      if control.isEmpty {
        control = ids
        reference = digest
      }
      guard ids == control && reference == digest else {
        print(
          "ERROR shape \(shape) token match \(ids == control), cache match \(reference == digest)")
        exit(1)
      }
      guard zip(lengths, rows).allSatisfy({ $0 + steps == $1.position }) else { exit(2) }
      let record: [String: Any] = [
        "shape": shape, "lengths": lengths, "round": pair, "order": arm,
        "variant": model.experiment ? "batch" : "control", "state": digest,
        "tokens": ids, "ns": ns, "thermal": ProcessInfo.processInfo.thermalState.rawValue,
      ]
      let data = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
      FileHandle.standardOutput.write(data + Data([10]))
    }
  }
}
for i in chosen { try run(i) }

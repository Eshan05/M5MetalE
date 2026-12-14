import Foundation
import CryptoKit
import Metal
@testable import MetalEngine

struct Prompt: Decodable {
    let name: String
    let prefix, nextTurn: [Int]
}

func memory() -> (Double, Double) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    precondition(status == KERN_SUCCESS)
    return (Double(info.phys_footprint)/1e6, Double(info.ledger_phys_footprint_peak)/1e6)
}

let context = try MetalContext()
let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: context, quantizedHead: true)
let session = try LFM3Session(engine: model, maxContext: 32768, fullAttentionCache: .int8)
let suppress: [UInt32] = [124899, 125012, 125015, 125032]
let fixtures = try JSONDecoder().decode([Prompt].self, from: Data(contentsOf: URL(fileURLWithPath: "fixtures.json")))
let prompt = fixtures.first { $0.name == "incident-handoff" }!
let inputs = prompt.prefix + prompt.nextTurn
precondition(inputs.count == 32640)
_ = try model.forward(tokenIDs: Array(inputs.dropLast()), session: session, argmaxOnly: true, suppressing: suppress)
var rolling = session.convHistory.compactMap { $0 }
for (i, layer) in model.layers.enumerated() where layer.type == "sliding_attention" {
    rolling += [session.kCache[i]!, session.vCache[i]!]
}
let saved = rolling.map { ($0, Data(bytes: $0.contents(), count: $0.length)) }
var reference: [UInt32]?
print("ready")
fflush(stdout)
while let line = readLine() {
    try autoreleasepool {
        let decode = line == "0" ? model.decodePrepared : model.decodeResident
        for (b, bytes) in saved {
            bytes.copyBytes(to: b.contents().assumingMemoryBound(to: UInt8.self), count: b.length)
        }
        session.position = inputs.count-1
        context.gpuTimes.removeAll(keepingCapacity: true)
        var ids: [UInt32] = []
        var ticks: [UInt64] = []
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        let start = DispatchTime.now().uptimeNanoseconds
        try decode(inputs.last!, session, 128, suppress, [124900, 125014]) { id in
            ticks.append(DispatchTime.now().uptimeNanoseconds)
            ids.append(UInt32(id))
        }
        let wall = Double(DispatchTime.now().uptimeNanoseconds - start)/1e9
        precondition(ids.count == 128 && session.position == 32767 && context.gpuTimes.count == 128)
        if let reference { precondition(ids == reference) } else { reference = ids }
        let hash = ids.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
        let gaps = zip(ticks,ticks.dropFirst()).map { String(Int((Double($1-$0)/1000).rounded())) }
        let (mb, peak) = memory()
        print("\(wall),\(thermal),\(mb),\(peak),\(hash),\(gaps.joined(separator: " "))")
        fflush(stdout)
    }
}

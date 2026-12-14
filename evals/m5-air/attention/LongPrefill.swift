// Each invocation runs an excluded warmup and one independent, fresh session.
import CryptoKit
import Foundation
import MetalEngine

struct Prompt: Decodable {
    let name: String
    let prefix, nextTurn: [Int]
}

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }

func peakMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / 4)
    let status = withUnsafeMutablePointer(to: &info) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    precondition(status == KERN_SUCCESS)
    return Double(info.ledger_phys_footprint_peak) / 1e6
}

let cases = try JSONDecoder().decode([Prompt].self, from: FileHandle.standardInput.readDataToEndOfFile())
let name = CommandLine.arguments[1]
let prompt = cases.first { $0.name == name }!
let ids = prompt.prefix + prompt.nextTurn
precondition(ids.count == 32640)
let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"),
                             ctx: MetalContext(), quantizedHead: true)
let blocked: [UInt32] = [124899, 125012, 125015, 125032]
for length in [1024, ids.count] {
    let session = try LFM3Session(engine: model, maxContext: 32768, fullAttentionCache: .int8)
    let prefix = Array(ids.suffix(length).dropLast())
    var result: [Int] = []
    var times: [Double] = []
    let start = now()
    _ = try model.forward(tokenIDs: prefix, session: session, argmaxOnly: true, suppressing: blocked)
    let prefill = now() - start
    try model.decodePrepared(from: ids.last!, session: session, limit: 128,
                             suppressing: blocked, stop: [124900, 125014]) {
        result.append($0)
        times.append(now())
    }
    precondition(result.count == 128 && session.length == length + 127)
    if length == ids.count {
        let hash = SHA256.hash(data: try JSONEncoder().encode(result)).map { String(format: "%02x", $0) }.joined()
        let rate = Double(result.count - 1) / (times.last! - times.first!)
        print(name, prefill, times.first! - start, rate, peakMB(),
              ProcessInfo.processInfo.thermalState.rawValue, hash, separator: ",")
    }
}

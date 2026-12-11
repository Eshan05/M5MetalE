import Foundation
@testable import MetalEngine

struct Scenario: Decodable {
    let name: String
    let prefix: [Int]
    let nextTurn: [Int]
    let limit: Int
}

let usePreparedDecode = ProcessInfo.processInfo.environment["LFM3_PREPARED_DECODE"] == "1"

struct Result: Encodable {
    let preparedDecode = usePreparedDecode
    let name: String
    let trial: Int
    let prefix: Int
    let finalContext: Int
    let prefixMS: Double
    let ttftMS: Double
    let peakMB: Double
    let decodeRate: Double?
    let generated: [Int]
    let thermalState: Int
    let decodeThermalState: Int
    let p50TokenMS: Double?
    let p95TokenMS: Double?
}

func peakMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return status == KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak) / 1e6 : -1
}

let blocked: [UInt32] = [124899,125012,125015,125032]
let stop: Set<Int> = [124900,125014]
let trials = Int(ProcessInfo.processInfo.environment["TRIALS"] ?? "1")!
let cases = try JSONDecoder().decode([Scenario].self, from: Data(contentsOf: URL(fileURLWithPath: "cases.json")))
let names = Set(CommandLine.arguments.dropFirst())
let precision: LFM3Session.FullAttentionCache = switch ProcessInfo.processInfo.environment["CACHE"] {
case "q8": .int8
case "f16": .float16
default: .float32
}
let pause = Double(ProcessInfo.processInfo.environment["BENCH_PAUSE"] ?? "3")!
let selected = cases.filter { names.isEmpty || names.contains($0.name) }
precondition(!selected.isEmpty)
let ctx = try MetalContext()
let gpu = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: ctx, quantizedHead: true)
if precision != .float32 {
    _ = try ctx.pipeline(precision == .int8 ? "attention_gqa_q8" : "attention_gqa_f16", in: "lfm3_gqa")
}

@MainActor func next(_ ids: [Int], _ session: LFM3Session?) throws -> Int {
    Int(try gpu.forward(tokenIDs: ids, session: session, argmaxOnly: true, suppressing: blocked)[0])
}
@MainActor func measure(_ test: Scenario, trial: Int) throws -> [Result] {
    let session = try LFM3Session(engine: gpu, maxContext: LFM3Session.supportedContext, fullAttentionCache: precision)
    let started = DispatchTime.now()
    _ = try next(test.prefix, session)
    let prepared = DispatchTime.now()
    precondition(session.length == test.prefix.count)
    let prefixMS = Double(prepared.uptimeNanoseconds - started.uptimeNanoseconds) * 1e-6
    let replays = Int(ProcessInfo.processInfo.environment["REPLAYS"] ?? "3")!
    var buffers = session.convHistory.compactMap { $0 }
    for (index,layer) in gpu.layers.enumerated() where layer.type == "sliding_attention" {
        buffers += [session.kCache[index]!, session.vCache[index]!]
    }
    let snapshot = buffers.map { ($0, Data(bytes: $0.contents(), count: $0.length)) }
    return try (0..<replays).map { replay in
        if replay > 0 {
            for (buffer,data) in snapshot {
                data.copyBytes(to: buffer.contents().assumingMemoryBound(to: UInt8.self), count: data.count)
            }
            session.position = test.prefix.count
        }
        Thread.sleep(forTimeInterval: pause)
        let request = DispatchTime.now()
        let decodeThermalState = ProcessInfo.processInfo.thermalState.rawValue
        var token = try next(test.nextTurn, session)
        let first = DispatchTime.now()
        var last = first
        var output: [Int] = []
        var tokenMS: [Double] = []
        func record(_ id: Int) {
            let time = DispatchTime.now()
            if !output.isEmpty { tokenMS.append(Double(time.uptimeNanoseconds - last.uptimeNanoseconds) * 1e-6) }
            output.append(id)
            last = time
        }
        if usePreparedDecode {
            if token >= 0, !stop.contains(token), test.limit > 0 {
                record(token)
                // As in the serial loop, consume every returned ID including the
                // last. Discard the prediction beyond the requested output limit.
                try gpu.decodePrepared(from: token, session: session, limit: test.limit,
                                       suppressing: blocked, stop: stop) { id in
                    if output.count < test.limit && !stop.contains(id) { record(id) }
                }
            }
        } else {
            while !stop.contains(token) && output.count < test.limit && token >= 0 {
                record(token)
                token = try next([token], session)
            }
        }
        let seconds = Double(last.uptimeNanoseconds - first.uptimeNanoseconds) * 1e-9
        precondition(session.length == test.prefix.count + test.nextTurn.count + output.count)
        let sorted = tokenMS.sorted()
        func percentile(_ q: Double) -> Double? {
            sorted.isEmpty ? nil : sorted[Int(ceil(Double(sorted.count) * q)) - 1]
        }
        return Result(name: test.name, trial: trial * replays + replay, prefix: test.prefix.count,
                      finalContext: session.length, prefixMS: prefixMS,
                      ttftMS: Double(first.uptimeNanoseconds - request.uptimeNanoseconds) * 1e-6,
                      peakMB: peakMB(), decodeRate: output.count > 1 ? Double(output.count - 1) / seconds : nil,
                      generated: output, thermalState: ProcessInfo.processInfo.thermalState.rawValue,
                      decodeThermalState: decodeThermalState,
                      p50TokenMS: percentile(0.5), p95TokenMS: percentile(0.95))
    }
}
do {
    let warm = try LFM3Session(engine: gpu, maxContext: LFM3Session.supportedContext, fullAttentionCache: precision)
    let pick = try next(Array(cases[0].prefix.prefix(128)), warm)
    _ = try next([pick], warm)
}
for trial in 0..<trials {
    for test in selected {
        let rows = try measure(test, trial: trial)
        for row in rows { print(String(decoding: try JSONEncoder().encode(row), as: UTF8.self)) }
    }
}

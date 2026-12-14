// Compare admission policies using the real text scheduler as the control.
import Foundation
import CryptoKit
@testable import MetalEngine

let prompts = try JSONDecoder().decode([[Int]].self, from: FileHandle.standardInput.readDataToEndOfFile())
let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: MetalContext(), quantizedHead: true)
let block: [UInt32] = [124899, 125012, 125015, 125032]
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-6 }
print("round,chunk,stall_ms,new_first_ms,total_ms,ids_sha256")
var reference: [[Int]]?
for r in 0...4 {
    for size in (r%2 == 0 ? [0,512,256] : [256,512,0]) {
        try autoreleasepool {
            let short = Array(prompts[0].suffix(64)), long = Array(prompts[1].prefix(4608))
            let scheduler = try ContinuousBatch(model: model, capacity: 2, precision: .int8, stop: [], suppressing: block)
            try scheduler.submit(id: 0, prompt: short, limit: 32)
            let active = try LFM3Session(engine: model, maxContext: short.count+31, fullAttentionCache: .int8)
            let initial = size == 0 ? try scheduler.step()[0].token! :
                try model.startPrompts([short], sessions: [active], suppressing: block)[0]
            var ids = [[initial], [Int]()], gaps = [Double](), first = 0.0
            let t = now()
            var previous = t
            func record(_ id: Int, _ token: Int) {
                let ms = now()
                if id == 0 { gaps.append(ms - previous); previous = ms }
                if id == 1 && ids[1].isEmpty { first = ms - t }
                ids[id].append(token)
            }
            if size == 0 {
                try scheduler.submit(id: 1, prompt: long, limit: 16)
                while !scheduler.isEmpty {
                    for e in try scheduler.step() { record(e.id, e.token!) }
                }
            } else {
                // Let the active session emit a token between admission chunks.
                let s = try LFM3Session(engine: model, maxContext: long.count+15, fullAttentionCache: .int8)
                for i in stride(from: 0, to: long.count, by: size) {
                    let end = min(i+size, long.count)
                    let x = try model.forward(tokenIDs: Array(long[i..<end]), session: s, argmaxOnly: true, suppressing: block)
                    if end == long.count { record(1, Int(x[0])) }
                    record(0, try model.decodeStep([ids[0].last!], sessions: [active], suppressing: block)[0])
                }
                while ids[0].count < 32 || ids[1].count < 16 {
                    let rows = [0,1].filter { ids[$0].count < [32,16][$0] }
                    let outputs = try model.decodeStep(rows.map { ids[$0].last! },
                        sessions: rows.map { $0 == 0 ? active : s }, suppressing: block)
                    for (i, token) in zip(rows, outputs) { record(i, token) }
                }
            }
            let elapsed = now()-t
            precondition(ids.map(\.count) == [32,16])
            if let reference { precondition(reference == ids) } else { reference = ids }
            let hash = SHA256.hash(data: try JSONEncoder().encode(ids)).map { String(format:"%02x",$0) }.joined()
            if r > 0 { print(r,size,gaps.max()!,first,elapsed,hash,separator:","); fflush(stdout) }
        }
    }
}

import Foundation
@testable import MetalEngine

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

struct Case: Decodable {
    let prefix: [Int]
    let nextTurn: [Int]
    let limit: Int
}
struct Row: Encodable {
    let idx: Int, start: Double, wall: Double, first: Double, last: Double
    let times: [Double], gpuSeconds: Double, generated: [Int], peakMB: Double
    let prompt_eval_count: Int, eval_count: Int, cacheLength: Int, thermal: Int
}
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }
func thermal() -> Int { ProcessInfo.processInfo.thermalState.rawValue }
let data = try Data(contentsOf: URL(fileURLWithPath:"cases.json"))
let test = try JSONDecoder().decode([Case].self,from:data)[0]
let ids = test.prefix + test.nextTurn
precondition(ids.count == 32640 && test.limit == 128)
let blocked: [UInt32] = [124899,125012,125015,125032]
let layout: MetalContext.ProjectionLayout = CommandLine.arguments.dropFirst(3).first == "--four-rows"
    ? .fourRows : .standard
print("Projection layout", layout)
let ctx = try MetalContext(projectionLayout: layout)
let model = try LFM3GPUModel(leanFrom: OllamaModel(name:"lfm3-omni:latest"),ctx:ctx,quantizedHead:true)
let session = try LFM3Session(engine:model,maxContext:32768,fullAttentionCache:.int8)
@MainActor func forward(_ prompt:[Int]) throws -> Int {
    Int(try model.forward(tokenIDs:prompt,session:session,argmaxOnly:true,suppressing:blocked)[0])
}
let prep=now()
_ = try forward(Array(ids.dropLast()))
let cached=session.length
precondition(cached==32639)
var rolling=session.convHistory.compactMap{$0}
for (i,l) in model.layers.enumerated() where l.type=="sliding_attention" {
    rolling += [session.kCache[i]!, session.vCache[i]!]
}
// Full-attention buffers are append-only. Only reset the cursor for these.
let saved=rolling.map{($0,Data(bytes:$0.contents(),count:$0.length))}
print("prefix",cached,now()-prep,"restore bytes",saved.reduce(0){$0+$1.1.count})
let duration=Double(CommandLine.arguments[1])!
let path=CommandLine.arguments[2]
precondition(!FileManager.default.fileExists(atPath:path))
precondition(FileManager.default.createFile(atPath:path,contents:nil))
let stream=try FileHandle(forWritingTo:URL(fileURLWithPath:path))
let encoder=JSONEncoder()
var began=now(),i = -1, mark=0.0
while i<0 || now()-began < duration {
    let request=now()
    if i>=0 {
        for (buf,copy) in saved {
            copy.copyBytes(to:buf.contents().assumingMemoryBound(to:UInt8.self),count:copy.count)
        }
        session.position=cached
    }
    var outputs=[Int](), times=[Double]()
    outputs.reserveCapacity(test.limit)
    times.reserveCapacity(test.limit)
    try model.decodePrepared(from: ids.last!, session: session, limit: test.limit,
                             suppressing: blocked, stop: [124900, 125014]) { token in
        times.append(now() - request)
        outputs.append(token)
    }
    let r=Row(idx:i,start:request-began,wall:now()-request,first:times[0],last:times.last!,
              times:times,gpuSeconds:model.lastGPUSeconds,generated:outputs,peakMB:peakMB(),prompt_eval_count:ids.count,eval_count:times.count,
              cacheLength:session.length,thermal:thermal())
    var bytes=try encoder.encode(r)
    bytes.append(10)
    try stream.write(contentsOf:bytes)
    precondition(r.eval_count==128 && session.length==32767 && outputs.last != 124900 && outputs.last != 125014)
    if i<0 || r.start>=mark {
        print(Date(),i,r.start,127/(r.last-r.first),r.thermal)
        fflush(nil)
        if i>=0 { mark+=10 }
    }
    if i<0 {began=now()}
    i+=1
}
try stream.close()
print("done",now()-began,i)

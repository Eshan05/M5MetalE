import Foundation
import MetalEngine
import Darwin
struct Prompt: Decodable { let prompt:String; let ids:[Int]; let limit:Int }
let args = CommandLine.arguments
let prompts = try JSONDecoder().decode([Prompt].self,from:Data(contentsOf: URL(fileURLWithPath:args[1])))
let tok = try SpeechPrompt(store:OllamaModel(name:"lfm3-omni:latest"))
private func peakMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    precondition(status == KERN_SUCCESS && info.ledger_phys_footprint_peak > 0)
    return Double(info.ledger_phys_footprint_peak) / 1e6
}
let model = try LFM3GPUModel(leanFrom: OllamaModel(name:"lfm3-omni:latest"), ctx:MetalContext(), quantizedHead: !args.contains("bf"))
func now()->Double { Double(DispatchTime.now().uptimeNanoseconds)/1e9 }
let precision:LFM3Session.FullAttentionCache = args.contains("q8") ? .int8 : .float32
let batch = try ContinuousBatch(model:model,precision:precision,groupShortPrompts: !args.contains("serial"))
try batch.submit(id:-1,prompt:[124894,42,43],limit:2)
do {try batch.submit(id:-1,prompt:[42],limit:1); fatalError()} catch ContinuousBatch.Failure.duplicateID {}
_ = try batch.step()
batch.cancel(id:-1)
precondition(batch.isEmpty)
for _ in 0..<2 {
 let warm=try ContinuousBatch(model:model,precision:precision,groupShortPrompts: !args.contains("serial"))
 for i in 0..<4 {try warm.submit(id:i,prompt:[124894,31+i,42,43,44],limit:8)}
 while !warm.isEmpty { _ = try warm.step() }
}
let modes=args[3].split(separator:",").map{Int($0)!}
for trial in -1..<(Int(args[2])!) {
 let startMode = max(0,trial/2) % modes.count
 let order=Array(modes[startMode...])+Array(modes[..<startMode])
 for mode in (trial%2==1 ? Array(order.reversed()):order){
 model.groupConv = mode == 1

 var out=[[Int]](repeating:[],count:prompts.count)
 var stamps=[[Double]](repeating:[],count:prompts.count)
 var gpu=[Double](), times=[Double](),widths=[Int]()
 let start=now()
 for (i,p) in prompts.enumerated() {
  let raw = try tok.english(p.prompt)
  let startUser = raw.firstIndex(of:124900)!+2
  let encoded = [124894] + Array(raw[startUser..<(raw.count-1)])
  precondition(encoded == p.ids)
  try batch.submit(id:i,prompt:encoded,limit:p.limit)
 }
 while !batch.isEmpty {
  widths.append(batch.activeCount)
  let t=now()
  let events=try batch.step()
  times.append(now()-t);gpu.append(model.lastGPUSeconds)
  for e in events { if let token=e.token {out[e.id].append(token);stamps[e.id].append(now()-start)} }
 }
 let total=now()-start
 let data:[String:Any]=["peakMB":peakMB(),"gpu":gpu,"trial":trial,"mode":mode,"ids":out,"times":times,"widths":widths,"timestamps":stamps,"total":total,"rate":Double(out.flatMap{$0}.count)/total,"thermal":ProcessInfo.processInfo.thermalState.rawValue]
 print(String(decoding:try JSONSerialization.data(withJSONObject:data),as:UTF8.self));fflush(nil)
 if trial==0 && args.contains("verify") {
  for (i,p) in prompts.enumerated(){
   var gold=[Int]()
   let session=try LFM3Session(engine:model,maxContext:p.ids.count+p.limit-1,fullAttentionCache:precision)
   for j in 0..<p.limit {
    let a=Int(try model.forward(tokenIDs:j==0 ? p.ids:[gold.last!],session:session,argmaxOnly:true)[0])
    if a==124900 || a==125014 {break}
    gold.append(a)
   }
   if gold != out[i] { print("Mismatch",i,zip(gold,out[i]).prefix(while:{$0==$1}).count,gold.count,out[i].count);exit(3) }
  }
 }
}

}

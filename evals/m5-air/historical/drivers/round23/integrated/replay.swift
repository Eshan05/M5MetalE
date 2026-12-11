import Metal
import Foundation
@testable import MetalEngine
struct Case:Decodable {let name:String;let prefix:[Int];let nextTurn:[Int];let limit:Int}
struct Screen:Encodable {let name:String;let index:Int;let current:Int;let values:[[Double]]}
struct Row:Encodable {
 let name:String,mode:String,round:Int,generated:[Int],gaps:[Double],time:Double,gpu:Double,accepted:Int,attempted:Int,thermal:Int,peak:Double
}
func now()->Double {Double(DispatchTime.now().uptimeNanoseconds)*1e-9}
func peakMB() -> Double {
 var info=task_vm_info_data_t()
 var count=mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size/MemoryLayout<integer_t>.size)
 let status=withUnsafeMutablePointer(to:&info){ptr in
  ptr.withMemoryRebound(to:integer_t.self,capacity:Int(count)){task_info(mach_task_self_,task_flavor_t(TASK_VM_INFO),$0,&count)}
 }
 return status==KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak)/1e6 : -1
}
let engine=try MetalContext()
let model=try LFM3GPUModel(leanFrom: OllamaModel(name:"lfm3-omni:latest"),ctx:engine,quantizedHead:true)
let blocked:[UInt32]=[124899,125012,125015,125032]
let args=CommandLine.arguments
let cases=try JSONDecoder().decode([Case].self,from:Data(contentsOf:URL(fileURLWithPath:args[1])))
let json=JSONEncoder()
func log(_ msg:String){FileHandle.standardError.write(Data((msg+"\n").utf8))}
func emit<T:Encodable>(_ value:T) throws { print(String(decoding:try json.encode(value),as:UTF8.self)); fflush(nil) }
log(model.layers.map{$0.type}.joined(separator:","))
@MainActor func run(_ test:Case)throws {
 let s=try LFM3Session(engine:model,maxContext:32768,fullAttentionCache:.int8)
 let prompt=test.prefix+test.nextTurn,last=prompt.last!
 let a=now()
 _=try model.forward(tokenIDs:Array(prompt.dropLast()),session:s,argmaxOnly:true,suppressing:blocked)
 let cached=s.length
 precondition(cached+1==prompt.count && cached+test.limit<=s.maxContext)
 log("\(test.name) cached \(cached), prefill \(now()-a)")
 var rolling=s.convHistory.compactMap{$0}
 for (i,l) in model.layers.enumerated() where l.type=="sliding_attention"{rolling += [s.kCache[i]!,s.vCache[i]!]}
 let saved=rolling.map{($0,Data(bytes:$0.contents(),count:$0.length))}
 var reference=[Int]()
 let modes=args[3].split(separator:",").map(String.init)
 precondition(modes.first=="serial")
 for round in -1..<Int(args[2])! {
  let k=round<0 ? 0 : (round/2)%modes.count
  let rotate=Array(modes[k...])+Array(modes[..<k])
  for mode in round>0 && round%2==1 ? Array(rotate.reversed()):rotate {
   for (buf,copy) in saved {copy.copyBytes(to:buf.contents().assumingMemoryBound(to:UInt8.self),count:copy.count)}
   s.position=cached
   var generated=[Int](),times=[Double](),item=last,gpu=0.0,hits=0,tries=0
   let start=now()
   if mode=="both" {
    try model.decodePrepared(from:last,session:s,limit:test.limit,suppressing:blocked,stop:[124900,125014]) { token in
        generated.append(token);times.append(now()-start)
    }
    gpu=model.lastGPUSeconds
   } else {
   while generated.count<test.limit {
    item=Int(try model.forward(tokenIDs:[item],session:s,argmaxOnly:true,suppressing:blocked)[0])
    gpu+=model.lastGPUSeconds
    generated.append(item);times.append(now()-start)
    if item==124900 || item==125014 {break}
   }
   }
   let elapsed=now()-start
   try emit(Row(name:test.name,mode:mode,round:round,generated:generated,gaps:times,time:elapsed,gpu:gpu,accepted:hits,attempted:tries,thermal:ProcessInfo.processInfo.thermalState.rawValue,peak:peakMB()))
   if reference.isEmpty {reference=generated}
   precondition(reference==generated && s.length==cached+generated.count)
  }
 }
}
for t in cases where args.count<5 || args.dropFirst(4).contains(t.name) {try run(t)}

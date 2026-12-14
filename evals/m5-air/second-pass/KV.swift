// Only benchmark fixtures. Stream full-attention KV in layer, K/V order to the scorer.
import Foundation
import Metal

@testable import MetalEngine

let ids = try JSONDecoder().decode([Int].self, from: FileHandle.standardInput.readDataToEndOfFile())
precondition(ids.count == 32640)
let model = try LFM3GPUModel(
  leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: MetalContext(), quantizedHead: true)
let session = try LFM3Session(engine: model, maxContext: 32768, fullAttentionCache: .int8)
_ = try model.forward(tokenIDs: ids, session: session, argmaxOnly: true)
precondition(session.length == ids.count)
var full = 0
for (index, layer) in model.layers.enumerated() where layer.type == "full_attention" {
  full += 1
  for buffer in [session.kCache[index]!, session.vCache[index]!] {
    precondition(buffer.length == 32768 * 4 * 136 && ids.count % 4 == 0)
    FileHandle.standardOutput.write(Data(bytes: buffer.contents(), count: ids.count * 4 * 136))
  }
}
precondition(full == 6)

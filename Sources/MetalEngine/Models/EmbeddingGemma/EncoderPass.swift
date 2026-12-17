import Foundation
import Metal

/// One bidirectional pass, with scratch buffers shared by successive layers.
/// Projections use 16 or 32 rows per tile. Vision attention reads 64-row blocks.
/// Only real rows contribute to pooling, attention and token counts.
final class EncoderPass {
    let model: EmbeddingGemma
    let count, grid, width, padded: Int
    let hidden, packed, branch, normed, gate, up, q, k, v, context: MTLBuffer
    private let queryAux: MTLBuffer?
    let bounds: MTLBuffer
    let grouped: Bool
    let expanded: MTLBuffer?
    private let reusable: Bool
    private var queryRows: Int { count <= 16 ? 16 : 32 }
    private var pending: MTLCommandBuffer?
    private var encoding = true
    private var command: MTLCommandBuffer
    private var encoder: MTLComputeCommandEncoder
    var vision: Bool { grid > 0 }
    var sumsOnDevice: Bool { !vision && !grouped && count >= 1024 }

    init(_ model: EmbeddingGemma, count: Int, grid: Int, lengths: [Int] = []) throws {
        self.model = model
        self.count = count
        self.grid = grid
        let w = grid > 0 ? 768 : 512
        let m = (count+63)/64*64
        width = w
        padded = m
        let reuse = grid == 0 && lengths.count == 1 && m == 64
        reusable = reuse
        var slot = 0
        func allocate(_ size: Int) throws -> MTLBuffer {
            defer { slot += 1 }
            if reuse, slot < model.queryBuffers.count {
                guard model.queryBuffers[slot].length == size*m*4 else { throw MetalEngineError.commandBufferFailed }
                return model.queryBuffers[slot]
            }
            guard let b = model.ctx.device.makeBuffer(length: size*m*4, options: .storageModeShared)
                else { throw MetalEngineError.commandBufferFailed }
            if reuse {
                guard model.queryBuffers.reduce(b.allocatedSize, { $0 + $1.allocatedSize }) <= 16*1024*1024
                    else { throw MetalEngineError.commandBufferFailed }
                model.queryBuffers.append(b)
            }
            return b
        }
        hidden = try allocate(w)
        packed = try allocate(2*w)
        branch = try allocate(768)
        normed = try allocate(w)
        gate = try allocate(grid > 0 ? w/2 : 4*w)
        up = try allocate(grid > 0 ? w/2 : 4*w)
        // Vision packs each projection immediately. Its FP32 scratch can
        // reuse branch until the output projection consumes context.
        q = grid > 0 ? branch : try allocate(2048)
        k = grid > 0 ? branch : try allocate(w)
        v = grid > 0 ? branch : try allocate(w)
        context = try allocate(grid > 0 ? w : 2048)
        // Ten activation buffers and the PLE auxiliary occupy 5.94 MiB at 64 rows.
        queryAux = reuse ? try allocate(24*w) : nil

        grouped = lengths.count > 1
        // Each packed row sees only its own sequence, including for RoPE.
        if grouped {
            var spans: [SIMD2<UInt32>] = []
            for length in lengths {
                let span = SIMD2(UInt32(spans.count), UInt32(spans.count+length))
                spans += Array(repeating: span, count: length)
            }
            guard spans.count == count, let buffer = model.ctx.buffer(spans)
                else { throw MetalEngineError.commandBufferFailed }
            bounds = buffer
        } else { bounds = packed } // never read for an ungrouped request
        if grid == 0 && count >= 192 {
            // Stream the per-layer projection. The FFN and global Q matrices are now the widest.
            guard let scratch = model.ctx.device.makeBuffer(length: 512*2048*2, options: .storageModeShared)
                else { throw MetalEngineError.commandBufferFailed }
            expanded = scratch
        } else { expanded = nil }
        guard let cb = model.ctx.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder()
            else { throw MetalEngineError.commandBufferFailed }
        command = cb
        encoder = enc
    }

    // Keep at most two slices in flight on the same ordered queue. A foreground
    // pass has its own activations and cannot overwrite a suspended pass.
    private func checkpoint() throws {
        guard let service = model.serviceQuery else { return }
        encoder.endEncoding()
        encoding = false
        command.commit()
        let previous = pending
        pending = command
        previous?.waitUntilCompleted()
        if let error = previous?.error { throw error }
        try service()
        guard let cb = model.ctx.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder()
            else { throw MetalEngineError.commandBufferFailed }
        command = cb
        encoder = enc
        encoding = true
    }

    struct Operation {
        let pipeline: MTLComputePipelineState
        let buffers: [MTLBuffer]
        let args: [Int]
        let groups: Int
        let offsets: [Int]
    }
    private var recording = [Operation]()

    private func dispatch(_ name: String, _ buffers: [MTLBuffer], _ args: [Int], _ groups: Int, offsets: [Int] = []) throws {
        let op = Operation(pipeline: try model.pipeline(name), buffers: buffers, args: args,
                           groups: groups, offsets: offsets)
        if reusable { recording.append(op) }
        encode(op)
    }

    private func encode(_ op: Operation) {
        let buffers = op.buffers, offsets = op.offsets
        encoder.setComputePipelineState(op.pipeline)
        for (i,b) in buffers.enumerated() { encoder.setBuffer(b, offset: i < offsets.count ? offsets[i] : 0, index: i) }
        for (i,x) in op.args.enumerated() {
            var u = UInt32(x)
            encoder.setBytes(&u, length: 4, index: buffers.count+i)
        }
        encoder.dispatchThreadgroups(MTLSize(width: op.groups,height: 1,depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32,height: 1,depth: 1))
    }

    private func linear(_ name: String, _ x: MTLBuffer, _ y: MTLBuffer, _ input: Int, _ output: Int,
                        dense: Bool = false, rows: Int? = nil, alreadyPacked: Bool = false) throws {
        let tiles = ((rows ?? count)+31)/32
        if !alreadyPacked { try dispatch("eg_pack", [x,packed], [], tiles*input) }
        if vision || dense {
            let weight = try model.weight(name, input*output)
            try dispatch("audio_projection", [packed,weight,y], [input,output,tiles], tiles*(output/32))
        } else {
            let weights = try model.projection(name, input, output)
            if let expanded {
                try dispatch("expand_nvfp4", weights+[expanded], [input], input*output/32)
                try dispatch("audio_projection", [packed,expanded,y], [input,output,tiles], tiles*(output/32))
            } else if reusable {
                try dispatch("eg_query\(queryRows)", weights+[packed,y], [input,output,tiles,0,tiles], tiles*(output/16))
            } else {
                try dispatch(count <= 16 ? "proj_short" : "proj_nvfp4", weights+[packed,y], [input,output,tiles,0,tiles], tiles*(output/32))
            }
        }
    }

    private func norm(_ x: MTLBuffer, _ out: MTLBuffer, _ name: String?, dim: Int, rows: Int) throws {
        let scale = try name.map { try model.weight($0, dim) } ?? packed
        try dispatch("eg_norm", [x,out,scale], [dim,name == nil ? 0 : 1], rows)
    }

    private func residual(_ prefix: String, scalar: String? = nil) throws {
        try norm(branch, branch, prefix+".weight", dim: width, rows: count)
        let factor = try scalar.map { try model.weight($0,1) } ?? packed
        try dispatch("eg_residual", [hidden,branch,factor], [scalar == nil ? 0 : 1], count*width/32)
    }

    private func prepare(_ name: String) throws {
        try dispatch("eg_norm_pack", [hidden,packed,try model.weight(name,width)], [width], count)
    }

    private func attention(_ prefix: String, full: Bool) throws {
        let d = vision ? 64 : (full ? 512 : 256)
        let heads = vision ? 12 : 4
        let suffix = vision ? ".linear.weight" : ".weight"
        for (name,buf,n) in [("q",q,heads*d),("k",k,width),("v",v,width)] {
            try linear(prefix+name+"_proj"+suffix, normed, buf, width, n, alreadyPacked: true)
            if vision {
                // The V projection is last, so it can retire the packed input.
                let dst = name == "q" ? gate : (name == "k" ? up : packed)
                let scale = name == "v" ? normed : try model.weight(prefix+name+"_norm.weight",d)
                try dispatch("eg_vision_head", [buf,dst,scale], [count*heads,name == "v" ? 0 : grid], padded*heads)
            } else if name != "v" {
                let scale = try model.weight(prefix+name+"_norm.weight",d)
                try dispatch("eg_norm_rotate", [buf,bounds,scale], [d,n/d,grouped ? 1 : 0], count*n/d)
            } else {
                try norm(buf, buf, nil, dim: d, rows: count*n/d)
            }
        }
        if count >= 2048 || vision { try checkpoint() }
        if vision {
            try dispatch("vision_online_attention", [gate,up,packed,context],
                         [count,heads,heads], ((count+15)/16)*heads)
        } else if count >= 128 && !grouped {
            // Reuse FFN buffers for scores and probabilities. A 256-row slab
            // needs at most 4*256*padded floats, even at the maximum context.
            try dispatch("eg_pack", [q,packed], [], padded*4*d/32)
            try dispatch("eg_pack", [k,normed], [], padded*512/32)
            try dispatch("vision_pad_half", [v,q], [count*512], padded*512/32)
            let end = (count+31)/32*32
            // Smaller local slabs cover fewer keys outside the ±513 window.
            let slab = !full && count >= 1024 ? 128 : 256
            // Global slabs span the entire context, so yield more frequently.
            let quantum = full ? (count > 4096 ? 256 : 512) : 2048
            for first in stride(from: 0, to: end, by: slab) {
                let rows = min(slab,end-first)
                let base = full ? 0 : max(0,first-544)
                let cols = (full ? end : min(end,first+rows+544)) - base
                let args = [d,first,rows,base,cols]
                try dispatch("eg_scores", [packed,normed,gate], args, 4*rows*cols/1024)
                try dispatch("eg_probabilities", [gate,up], args+[count], 4*rows)
                try dispatch("eg_values", [up,q,context], args, 4*rows*d/1024)
                if count >= 2048 && (first+rows == end || (first+rows) % quantum == 0) {
                    try checkpoint()
                }
            }
        } else {
            try dispatch("eg_attention", [q,k,v,context,bounds], [count,d,grouped ? 1 : 0], count*heads)
        }
        try linear(prefix+"o_proj"+suffix, context, branch, heads*d, width)
    }

    // One 16-column tile per SIMD group. A single dispatch covers independent
    // matrices sharing the same input. Keep each projection's own NVFP4 scales.
    private func parallel(_ prefix: String, queryWidth: Int? = nil) throws {
        let tiles = (count+queryRows-1)/queryRows
        let n = queryWidth ?? 2048
        let matrices: [(String, Int, MTLBuffer)] = queryWidth == nil
            ? [("gate",n,gate), ("up",n,up)]
            : [("q",n,q), ("k",512,k), ("v",512,v)]
        var inputs = [packed]
        var columns = 0
        for (name, size, output) in matrices {
            inputs += try model.projection(prefix+name+"_proj.weight",512,size)
            inputs.append(output)
            columns += size
        }
        // Metal requires all slots bound. Gate/up never selects a third tile.
        if queryWidth == nil { inputs += Array(inputs[1...3]) + [v] }
        try dispatch("eg_parallel\(queryRows)", inputs, [n,tiles,queryWidth == nil ? 0 : 1], tiles*(columns/16))
    }

    // Fuse the branch normalization and residual with preparation of the
    // next BF16 input. The PLE gate takes hidden directly without another norm.
    private func finishQueryBranch(_ name: String, next: String? = nil, scalar: String? = nil) throws {
        let w = try model.weight(name+".weight",512)
        let scale = try scalar.map { try model.weight($0,1) } ?? w
        let nextW = try next.map { try model.weight($0,512) } ?? w
        try dispatch("eg_norm_add", [hidden,branch,w,scale,packed,nextW],
                     [scalar == nil ? 0 : 1,next == nil ? 0 : 1], count)
    }

    // A single compact input has no sequence boundaries or sliding masks.
    // The packed output of each branch feeds the following projection.
    private func queryLayers(_ ple: MTLBuffer) throws {
        try prepare("language_model.layers.0.input_layernorm.weight")
        for i in 0..<24 {
            let layer = "language_model.layers.\(i)."
            let attn = layer+"self_attn."
            let d = i%6 == 5 ? 512 : 256
            try parallel(attn, queryWidth: 4*d)
            let qw = try model.weight(attn+"q_norm.weight",d)
            let kw = try model.weight(attn+"k_norm.weight",d)
            try dispatch("eg_heads", [q,k,v,qw,kw], [d,count], count*(4+1024/d))
            try dispatch("eg_query_attention", [q,k,v,packed], [count,d], count*4)
            try linear(attn+"o_proj.weight", packed, branch, 4*d, width, alreadyPacked: true)
            try finishQueryBranch(layer+"post_attention_layernorm", next: layer+"pre_feedforward_layernorm.weight")

            try parallel(layer+"mlp.")
            try dispatch("eg_gate_pack", [gate,up,packed], [0,0], count*width*4/32)
            try linear(layer+"mlp.down_proj.weight", packed, branch, width*4, width, alreadyPacked: true)
            try finishQueryBranch(layer+"post_feedforward_layernorm")

            let prefix = layer+"ple_block."
            try linear(prefix+"per_layer_input_gate.weight", packed, gate, width, width, alreadyPacked: true)
            try dispatch("eg_gate_pack", [gate,ple,packed], [24*width,i*width], count*width/32)
            try linear(prefix+"per_layer_projection.weight", packed, branch, width, width, alreadyPacked: true)
            let next = i == 23 ? "language_model.norm.weight" : "language_model.layers.\(i+1).input_layernorm.weight"
            try finishQueryBranch(prefix+"post_per_layer_input_norm", next: next, scalar: layer+"layer_scalar")
        }
        try linear("language_model.embedding_projection.weight", packed, branch, width, 768, dense: true, alreadyPacked: true)
    }

    // Only the initial token lookup is independent of context. Identical image
    // placeholder IDs can carry different features, so image passes supply no IDs.
    private func packLayerInputs(_ ids: [Int]?, into input: MTLBuffer) throws -> (rows: Int, mapping: MTLBuffer?) {
        if let ids, ids.count == count, count >= 1024 {
            var seen = [Int:UInt32]()
            var first = [UInt32]()
            let rows = ids.enumerated().map { i,id -> UInt32 in
                if let j = seen[id] { return j }
                let j = UInt32(first.count)
                seen[id] = j
                first.append(UInt32(i))
                return j
            }
            // Avoid indirection unless it removes at least a quarter of the rows.
            if first.count*4 <= count*3 {
                guard let indices = model.ctx.buffer(first), let mapping = model.ctx.buffer(rows)
                    else { throw MetalEngineError.commandBufferFailed }
                try dispatch("eg_gather", [hidden,input,indices], [], first.count*width/32)
                return (first.count, mapping)
            }
        }
        try dispatch("eg_pack", [hidden,input], [], padded*width/32)
        return (count,nil)
    }

    func run(textIDs: [Int]? = nil) throws -> [Float] {
        defer {
            if encoding { encoder.endEncoding() }
            pending?.waitUntilCompleted()
        }
        let length: Int
        if reusable, let plan = model.queryPlans.first(where: { $0.count == count }) {
            for op in plan.operations { encode(op) }
            length = count*768
        } else {
            length = try encodeLayers(textIDs)
        }
        encoder.endEncoding()
        encoding = false
        command.commit()
        command.waitUntilCompleted()
        if let error = pending?.error { throw error }
        if let error = command.error { throw error }
        if !recording.isEmpty {
            if model.queryPlans.count == 4 { model.queryPlans.removeFirst() }
            model.queryPlans.append((count,recording))
        }
        let output = sumsOnDevice ? hidden : branch
        return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self), count: length))
    }

    private func encodeLayers(_ textIDs: [Int]?) throws -> Int {
        var ple: MTLBuffer?
        var original: MTLBuffer?
        var projection: (rows: Int, mapping: MTLBuffer?) = (count,nil)
        let pleWeight = "language_model.ple.per_layer_model_projection.weight"
        let pleNorm = "language_model.ple.per_layer_projection_norm.weight"
        if vision {
            try linear("vision_tower.patch_embedder.input_proj.weight", hidden, hidden, width, width)
            let table = try model.weight("vision_tower.patch_embedder.position_embedding_table", 2*10240*width)
            try dispatch("eg_position", [hidden,table], [grid], count*width/32)
        } else if expanded != nil {
            // PLE projects the initial token embeddings, independent of the contextual states.
            // Preserve just that input and reuse the retired FFN up buffer for one layer at a time.
            guard let input = model.ctx.device.makeBuffer(length: padded*width*2, options: .storageModeShared)
                else { throw MetalEngineError.commandBufferFailed }
            projection = try packLayerInputs(textIDs, into: input)
            original = input
            ple = up
        } else {
            let aux: MTLBuffer
            if let queryAux { aux = queryAux }
            else {
                guard let b = model.ctx.device.makeBuffer(length: padded*24*width*4, options: .storageModeShared)
                    else { throw MetalEngineError.commandBufferFailed }
                aux = b
            }
            ple = aux
            try linear(pleWeight, hidden, aux, width, 24*width)
            // RMSNorm after dividing by sqrt(width), per token and per layer.
            try dispatch("eg_ple_norm", [aux,try model.weight(pleNorm,width)], [], count*24)
        }
        if reusable, let ple {
            try queryLayers(ple)
            return count*768
        }
        for i in 0..<(vision ? 16 : 24) {
            let layer = (vision ? "vision_tower.encoder.layers." : "language_model.layers.") + String(i) + "."
            try prepare(layer+"input_layernorm.weight")
            try attention(layer+"self_attn.", full: i%6 == 5)
            try residual(layer+"post_attention_layernorm")
            if vision || count >= 4096 { try checkpoint() }
            let suffix = vision ? ".linear.weight" : ".weight"
            if vision {
                // Keep the normalized input independent of the packed GeGLU
                // output. Only the attention operands use gate and up here.
                let scale = try model.weight(layer+"pre_feedforward_layernorm.weight",width)
                try dispatch("eg_norm_pack", [hidden,normed,scale], [width], count)
                let g = try model.weight(layer+"mlp.gate_proj"+suffix, width*width*4)
                let u = try model.weight(layer+"mlp.up_proj"+suffix, width*width*4)
                let tiles = (count+31)/32
                try dispatch("eg_vision_geglu", [normed,g,u,packed], [tiles], tiles*(width*4/32))
            } else {
                try prepare(layer+"pre_feedforward_layernorm.weight")
                try linear(layer+"mlp.gate_proj"+suffix, normed, gate, width, width*4, alreadyPacked: true)
                try linear(layer+"mlp.up_proj"+suffix, normed, up, width, width*4, alreadyPacked: true)
                if count >= 4096 { try checkpoint() }
                try dispatch("eg_gate_pack", [gate,up,packed], [0,0], count*width*4/32)
            }
            try linear(layer+"mlp.down_proj"+suffix, gate, branch, width*4, width, alreadyPacked: true)
            try residual(layer+"post_feedforward_layernorm")
            if count >= 4096 { try checkpoint() }
            if let ple {
                let prefix = layer+"ple_block."
                try linear(prefix+"per_layer_input_gate.weight", hidden, gate, width, width)
                if let original, let expanded {
                    let weights = try model.projection(pleWeight, width, 24*width)
                    let elements = width*width
                    let tiles = (projection.rows+31)/32
                    // Packed nibbles and per-16 scales move together. The global scale is shared.
                    try dispatch("expand_nvfp4", weights+[expanded], [width], elements/32,
                                 offsets: [i*elements/2, i*elements/16])
                    try dispatch("audio_projection", [original,expanded,ple], [width,width,tiles], tiles*width/32)
                    try dispatch("eg_ple_norm", [ple,try model.weight(pleNorm,width)], [], projection.rows)
                }
                if let mapping = projection.mapping {
                    try dispatch("eg_lookup_gate", [gate,ple,packed,mapping], [], count*width/32)
                } else {
                    let slice = original == nil ? [24*width,i*width] : [0,0]
                    try dispatch("eg_gate_pack", [gate,ple,packed], slice, count*width/32)
                }
                try linear(prefix+"per_layer_projection.weight", gate, branch, width, width, alreadyPacked: true)
                try residual(prefix+"post_per_layer_input_norm", scalar: layer+"layer_scalar")
            }
            if vision || count >= 1024 || (count >= 192 && i % 4 == 3) {
                try checkpoint()
            }
        }
        let length: Int
        if vision {
            try dispatch("eg_pool", [hidden,branch], [grid], count/9*width/32)
            try norm(branch, normed, nil, dim: width, rows: count/9)
            try linear("embed_vision.embedding_projection.weight", normed, branch, width, 512, rows: count/9)
            length = count/9*512
        } else {
            try norm(hidden, normed, "language_model.norm.weight", dim: width, rows: count)
            try linear("language_model.embedding_projection.weight", normed, branch, width, 768, dense: true)
            if sumsOnDevice {
                // Sum in token order after projection, avoiding a full 768 x N readback.
                try dispatch("eg_sum", [branch,hidden], [count], 768/32)
                length = 768
            } else {
                length = count*768
            }
        }
        return length
    }
}

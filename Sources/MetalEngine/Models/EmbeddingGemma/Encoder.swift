import Foundation
import Metal
import ImageIO

/// Single-owner, reusable encoder for the Apple Silicon Ollama 440M checkpoint.
/// Callers supply raw text, including any task prefix, and optionally one image.
public final class EmbeddingGemma {
    public enum Failure: Error { case invalidBatch, unsupportedCheckpoint, invalidImage, emptyInput, invalidVector, unsupportedDevice }
    public static let model = "embeddinggemma-2:440m"
    // The worker may service one bounded foreground group at a safe GPU boundary.
    package var serviceQuery: (() throws -> Void)?
    // Only single, non-yielding text passes share the 64-row workspace.
    // The plans bind those same buffers and the immutable weights. No result cache.
    var queryBuffers = [MTLBuffer]()
    var queryPlans = [(count: Int, operations: [EncoderPass.Operation])]()
    let ctx: MetalContext
    let store: OllamaModel
    private let tokenizer: GemmaTokenizer
    private let table: MappedSafetensors
    private var tensors: [String: MTLBuffer] = [:]
    private var custom: [String: MTLComputePipelineState] = [:]

    public init(modelsRoot: URL? = nil) throws {
        ctx = try MetalContext()
        guard #available(macOS 26, *), ctx.device.supportsFamily(.apple10) else { throw Failure.unsupportedDevice }
        store = try OllamaModel(name: Self.model, modelsRoot: modelsRoot)
        guard let config = try JSONSerialization.jsonObject(with: store.rawData("config.json")) as? [String: Any],
              config["model_type"] as? String == "embedding_gemma2",
              config["vision_soft_tokens_per_image"] as? Int == 280 else { throw Failure.unsupportedCheckpoint }
        table = try MappedSafetensors(url: store.url("language_model.embed_tokens.weight"))
        let checkpoint = store
        tokenizer = try autoreleasepool { try GemmaTokenizer(store: checkpoint) }
    }

    func weight(_ name: String, _ count: Int, _ dtype: String = "BF16", file: MappedSafetensors? = nil) throws -> MTLBuffer {
        if let cached = tensors[name] { return cached }
        let source = try file ?? MappedSafetensors(url: store.url(name))
        let info = try source.info(name)
        let bytes = count * (dtype == "BF16" ? 2 : dtype == "U8" ? 1 : 4)
        guard info.dtype == dtype, info.end - info.start == bytes else { throw Failure.unsupportedCheckpoint }
        let buffer = try source.withTensor(name) { _, raw in
            guard let b = ctx.buffer(bytes: raw) else { throw MetalEngineError.commandBufferFailed }
            return b
        }
        tensors[name] = buffer
        return buffer
    }

    func projection(_ name: String, _ k: Int, _ n: Int) throws -> [MTLBuffer] {
        if let w = tensors[name], let s = tensors[name+".scale"], let g = tensors[name+".global_scale"] {
            return [w,s,g]
        }
        let file = try MappedSafetensors(url: store.url(name))
        guard try file.info(name).shape == [n,k/8] else { throw Failure.unsupportedCheckpoint }
        return try [weight(name, n*k/8, "U32", file: file),
                    weight(name+".scale", n*k/16, "U8", file: file),
                    weight(name+".global_scale", 1, "F32", file: file)]
    }

    // Older Metal compilers may lack cooperative input tensors. Keep the
    // staged shader if compilation or the device layout check fails.
    private func directQuery(rows: Int, source: String, options: MTLCompileOptions) throws {
        let block = rows == 16 ? 128 : 64
        let defines = "#define EG_DIRECT 1\n#define QUERY_ROWS \(rows)\n#define BLOCK_K \(block)\n#define TILE_COLUMNS 16\n"
        let library = try ctx.device.makeLibrary(source: defines + LFM3GPUModel.mppPrefillSource + "\n" + source, options: options)
        func make(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else { throw MetalEngineError.functionNotFound(name) }
            return try ctx.device.makeComputePipelineState(function: fn)
        }
        let check = try make("eg_check_layout")
        guard check.threadExecutionWidth == 32,
              let flags = ctx.buffer([UInt32](repeating: 0, count: 32)),
              let command = ctx.queue.makeCommandBuffer(), let enc = command.makeComputeCommandEncoder()
            else { throw Failure.unsupportedDevice }
        enc.setComputePipelineState(check)
        enc.setBuffer(flags, offset: 0, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        let results = UnsafeBufferPointer(start: flags.contents().assumingMemoryBound(to: UInt32.self), count: 32)
        guard command.error == nil, results.allSatisfy({ $0 == 1 }) else { throw Failure.unsupportedDevice }
        let single = try make("eg_project")
        let parallel = try make("eg_parallel")
        custom["eg_query\(rows)"] = single
        custom["eg_parallel\(rows)"] = parallel
    }

    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        if name == "eg_scores" || name == "eg_values" || name == "eg_probabilities" {
            return try ctx.pipeline(name, in: "embedding_attention", metal4: true)
        }
        if name == "expand_nvfp4" { return try ctx.pipeline(name, in: "nvfp4_gemv", metal4: true) }
        if name == "audio_projection" || name == "vision_pad_half" {
            return try ctx.pipeline(name, in: name == "audio_projection" ? "audio_tensorops" : "vision_attention", metal4: true)
        }
        if let p = custom[name] { return p }
        let queryRows: Int?
        switch name {
        case "eg_query16", "eg_parallel16": queryRows = 16
        case "eg_query32", "eg_parallel32": queryRows = 32
        case "proj_nvfp4", "proj_short", "vision_online_attention": queryRows = nil
        default:
            return try ctx.pipeline(name, in: "embedding_gemma", metal4: true)
        }
        let options = MTLCompileOptions()
        guard #available(macOS 26, *) else { throw Failure.unsupportedDevice }
        options.languageVersion = .version4_0
        options.mathMode = .safe
        let source: String
        let functions: [(String, String)]
        if name == "vision_online_attention" {
            source = "#define VISION_QK_SCALE 1.0f\n" + (try ctx.shaderSource("vision_attention"))
            functions = [(name, name)]
        } else {
            let rows = queryRows ?? (name == "proj_short" ? 16 : 32)
            let columns = queryRows == nil ? 32 : 16
            let common = "#define QUERY_ROWS \(rows)\n#define BLOCK_K 32\n#define TILE_COLUMNS \(columns)\n"
                + LFM3GPUModel.mppPrefillSource
            if queryRows != nil {
                let query = try ctx.shaderSource("embedding_query")
                if (try? directQuery(rows: rows, source: query, options: options)) != nil,
                   let pipeline = custom[name] { return pipeline }
                source = common + "\n" + query
                functions = [("eg_query\(rows)", "proj_nvfp4"), ("eg_parallel\(rows)", "eg_parallel")]
            } else {
                source = common
                functions = [(name, "proj_nvfp4")]
            }
        }
        let library = try ctx.device.makeLibrary(source: source, options: options)
        for (key, function) in functions {
            guard let fn = library.makeFunction(name: function) else { throw MetalEngineError.functionNotFound(function) }
            custom[key] = try ctx.device.makeComputePipelineState(function: fn)
        }
        guard let pipeline = custom[name] else { throw MetalEngineError.functionNotFound(name) }
        return pipeline
    }

    public func embed(_ text: String, image: Data? = nil) throws -> (vector: [Float], tokens: Int) {
        guard !text.isEmpty || image != nil else { throw Failure.emptyInput }
        guard text.utf8.count <= 131072 else { throw MetalEngineError.contextLimitExceeded(8192) }
        var ids = [2] + tokenizer.encode(text)
        guard ids.count < 8192 else { throw MetalEngineError.contextLimitExceeded(8192) }
        var features: [Float] = []
        let imageStart = ids.count + 1
        if let image {
            features = try encodeImage(image)
            ids += [255999] + Array(repeating: 258880, count: features.count/512) + [258882]
        }
        ids.append(1)
        guard ids.count <= 8192 else { throw MetalEngineError.contextLimitExceeded(8192) }
        return try encode(ids, lengths: [ids.count], imageStart: imageStart, features: features)[0]
    }

    /// Batch compact text inputs in token space. Longer items use the same
    /// standalone path as a single request. No padding between sequences.
    public func embedTexts(_ texts: [String]) throws -> [(vector: [Float], tokens: Int)] {
        guard (1...32).contains(texts.count) else { throw Failure.invalidBatch }
        let rows = try texts.map { text -> [Int] in
            guard !text.isEmpty else { throw Failure.emptyInput }
            guard text.utf8.count <= 131072 else { throw MetalEngineError.contextLimitExceeded(8192) }
            let tokens = [2] + tokenizer.encode(text) + [1]
            guard tokens.count <= 8192 else { throw MetalEngineError.contextLimitExceeded(8192) }
            return tokens
        }
        // First-fit decreasing keeps long standalone documents from splitting
        // compact batches. Restore caller order before returning any vectors.
        let capacity = 320
        var groups = [[Int]](), remaining = [Int]()
        for i in rows.indices.sorted(by: { rows[$0].count > rows[$1].count }) {
            let n = rows[i].count
            if n < 128, let j = remaining.firstIndex(where: { $0 >= n }) {
                remaining[j] -= n
                groups[j].append(i)
            } else {
                remaining.append(n < 128 ? capacity-n : 0)
                groups.append([i])
            }
        }
        var output = Array(repeating: ([Float](),0), count: rows.count)
        for group in groups {
            try serviceQuery?()
            let batch = try encode(group.flatMap { rows[$0] }, lengths: group.map { rows[$0].count })
            for (i,row) in zip(group,batch) { output[i] = row }
        }
        return output
    }

    private func encode(_ ids: [Int], lengths: [Int], imageStart: Int = 0,
                        features: [Float] = []) throws -> [([Float], Int)] {
        let pass = try EncoderPass(self, count: ids.count, grid: 0, lengths: lengths)
        let x = pass.hidden.contents().bindMemory(to: Float.self, capacity: ids.count*512)
        try table.withTensor("language_model.embed_tokens.weight") { info, raw in
            guard info.shape == [262144,512], info.dtype == "BF16", raw.count == 262144*1024
                else { throw Failure.unsupportedCheckpoint }
            let words = raw.bindMemory(to: UInt16.self)
            for (i,id) in ids.enumerated() {
                guard (0..<262144).contains(id) else { throw Failure.unsupportedCheckpoint }
                for j in 0..<512 {
                    x[i*512+j] = Float(bitPattern: UInt32(words[id*512+j]) << 16) * Float(512).squareRoot()
                }
            }
        }
        for (i,f) in features.enumerated() { x[imageStart*512+i] = f }
        let y = try pass.run(textIDs: features.isEmpty ? ids : nil)
        var offset = 0
        return try lengths.map { length in
            var v = [Float](repeating: 0, count: 768)
            let size = pass.sumsOnDevice ? 768 : length*768
            for i in 0..<size { v[i%768] += y[offset+i] }
            offset += size
            let norm = v.reduce(Float.zero) { $0 + $1*$1 }.squareRoot()
            guard norm.isFinite, norm > 0 else { throw Failure.invalidVector }
            return (v.map { $0/norm }, length)
        }
    }

    private func encodeImage(_ data: Data) throws -> [Float] {
        guard data.count <= 8*1024*1024,
              data.starts(with: [137,80,78,71,13,10,26,10]) || data.starts(with: [255,216,255]),
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = properties[kCGImagePropertyPixelWidth] as? Int,
              let h = properties[kCGImagePropertyPixelHeight] as? Int,
              (1...16384).contains(w), (1...16384).contains(h), w*h <= 24_000_000,
              max(w,h) <= 280*min(w,h),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
              image.width == w, image.height == h else { throw Failure.invalidImage }
        let scale = sqrt(280.0 / Double(w*h))
        let cols = max(1,Int(Double(w)*scale)), rows = max(1,Int(Double(h)*scale))
        guard cols*rows <= 280 else { throw Failure.invalidImage }
        let width = cols*48, height = rows*48
        let input = try LFM3ImagePreprocess.decodeRGB(image)
        let pixels = LFM3ImagePreprocess.resizeBicubic(input.rgb, width: w, height: h, targetWidth: width, targetHeight: height)
        let pass = try EncoderPass(self, count: rows*cols*9, grid: cols*3)
        let x = pass.hidden.contents().bindMemory(to: Float.self, capacity: pixels.count)
        for y in 0..<height {
            for col in 0..<width {
                let patch = (y/16)*(width/16)+col/16
                let offset = patch*768 + ((y%16)*16+col%16)*3
                for c in 0..<3 { x[offset+c] = Float(pixels[(y*width+col)*3+c])/127.5 - 1 }
            }
        }
        return try pass.run()
    }
}

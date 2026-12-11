import Foundation
import Metal

/// Elementwise add on the GPU, with a CPU reference.
public enum VectorAdd {
    public static func cpu(_ a: [Float], _ b: [Float]) -> [Float] {
        zip(a, b).map(+)
    }

    public static func gpu(_ ctx: MetalContext, _ a: [Float], _ b: [Float]) throws -> [Float] {
        precondition(a.count == b.count)
        let count = a.count
        guard let bufA = ctx.buffer(a), let bufB = ctx.buffer(b),
              let bufOut = ctx.device.makeBuffer(
                  length: count * MemoryLayout<Float>.stride,
                  options: .storageModeShared
              )
        else { throw MetalEngineError.commandBufferFailed }
        let pso = try ctx.pipeline("vector_add", in: "vector_add")
        try ctx.run(
            pso,
            buffers: [(bufA, 0), (bufB, 1), (bufOut, 2)],
            threads: count
        )
        let out = bufOut.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: out, count: count))
    }

    /// Average GPU seconds per dispatch for `count` elements.
    public static func time(_ ctx: MetalContext, count: Int, repeats: Int) throws -> Double {
        let a = [Float](repeating: 1, count: count)
        let b = [Float](repeating: 2, count: count)
        guard let bufA = ctx.buffer(a), let bufB = ctx.buffer(b),
              let bufOut = ctx.device.makeBuffer(
                  length: count * MemoryLayout<Float>.stride,
                  options: .storageModeShared
              )
        else { throw MetalEngineError.commandBufferFailed }
        let pso = try ctx.pipeline("vector_add", in: "vector_add")
        return try ctx.run(
            pso,
            buffers: [(bufA, 0), (bufB, 1), (bufOut, 2)],
            threads: count,
            repeats: repeats
        )
    }
}

import Foundation
import Metal

/// Row-major GEMV: y = W x, W is rows x cols. GPU kernel + CPU reference.
public enum GEMV {
    public static func cpu(_ w: [Float], _ x: [Float], rows: Int, cols: Int) -> [Float] {
        precondition(w.count == rows * cols && x.count == cols)
        return (0..<rows).map { r in
            var acc: Float = 0
            for c in 0..<cols { acc += w[r * cols + c] * x[c] }
            return acc
        }
    }

    public static func gpu(_ ctx: MetalContext, _ w: [Float], _ x: [Float], rows: Int, cols: Int) throws -> [Float] {
        precondition(w.count == rows * cols && x.count == cols)
        guard let bufW = ctx.buffer(w), let bufX = ctx.buffer(x),
              let bufY = ctx.device.makeBuffer(
                  length: rows * MemoryLayout<Float>.stride,
                  options: .storageModeShared
              )
        else { throw MetalEngineError.commandBufferFailed }
        let pso = try ctx.pipeline("gemv_f32", in: "gemv")
        try ctx.run(
            pso,
            buffers: [(bufX, 0), (bufW, 1), (bufY, 2)],
            constants: [(UInt32(rows), 3), (UInt32(cols), 4)],
            threads: rows
        )
        let out = bufY.contents().bindMemory(to: Float.self, capacity: rows)
        return Array(UnsafeBufferPointer(start: out, count: rows))
    }

    /// Average GPU seconds per GEMV dispatch.
    public static func time(
        _ ctx: MetalContext, _ w: [Float], _ x: [Float],
        rows: Int, cols: Int, repeats: Int
    ) throws -> Double {
        guard let bufW = ctx.buffer(w), let bufX = ctx.buffer(x),
              let bufY = ctx.device.makeBuffer(
                  length: rows * MemoryLayout<Float>.stride,
                  options: .storageModeShared
              )
        else { throw MetalEngineError.commandBufferFailed }
        let pso = try ctx.pipeline("gemv_f32", in: "gemv")
        return try ctx.run(
            pso,
            buffers: [(bufX, 0), (bufW, 1), (bufY, 2)],
            constants: [(UInt32(rows), 3), (UInt32(cols), 4)],
            threads: rows,
            repeats: repeats
        )
    }
}

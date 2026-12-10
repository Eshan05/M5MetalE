import Foundation
import Metal

public enum MetalEngineError: Error, CustomStringConvertible {
    case noDevice
    case noCommandQueue
    case shaderNotFound(String)
    case functionNotFound(String)
    case commandBufferFailed

    public var description: String {
        switch self {
        case .noDevice: "No Metal device available"
        case .noCommandQueue: "Could not create a Metal command queue"
        case .shaderNotFound(let name): "Shader \(name).metal not found in bundle"
        case .functionNotFound(let name): "Function \(name) not found in library"
        case .commandBufferFailed: "Command buffer failed to create or encode"
        }
    }
}

/// Owns the Metal device and caches runtime-compiled libraries and pipelines.
///
/// The offline `metal` compiler is not required: MSL sources ship as plain
/// resources and are compiled in-process with `makeLibrary(source:options:)`.
public final class MetalContext {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    private var libraries: [String: MTLLibrary] = [:]
    private var pipelines: [String: MTLComputePipelineState] = [:]

    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw MetalEngineError.noDevice
        }
        guard let queue = device.makeCommandQueue() else {
            throw MetalEngineError.noCommandQueue
        }
        self.device = device
        self.queue = queue
    }

    /// Loads a shader source file shipped under `Shaders/` in the resource bundle.
    public func shaderSource(_ name: String) throws -> String {
        guard let url = Bundle.module.url(
            forResource: name, withExtension: "metal", subdirectory: "Shaders"
        ) else {
            throw MetalEngineError.shaderNotFound(name)
        }
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// Compiles (once) a shader file into a library.
    public func library(_ name: String) throws -> MTLLibrary {
        if let cached = libraries[name] { return cached }
        let source = try shaderSource(name)
        let options = MTLCompileOptions()
        // Deterministic numerics first; revisit per-kernel if it costs speed.
        options.mathMode = .safe
        let library = try device.makeLibrary(source: source, options: options)
        libraries[name] = library
        return library
    }

    /// Builds (once) a compute pipeline for `function` in shader file `libraryName`.
    public func pipeline(_ function: String, in libraryName: String) throws -> MTLComputePipelineState {
        let key = "\(libraryName):\(function)"
        if let cached = pipelines[key] { return cached }
        let library = try library(libraryName)
        guard let fn = library.makeFunction(name: function) else {
            throw MetalEngineError.functionNotFound(function)
        }
        let pso = try device.makeComputePipelineState(function: fn)
        pipelines[key] = pso
        return pso
    }

    /// Allocates a shared buffer holding `values`.
    public func buffer<T>(_ values: [T]) -> MTLBuffer? {
        values.withUnsafeBytes { bytes in
            device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
        }
    }

    /// Allocates a shared buffer by copying raw bytes (e.g. from a mapping).
    public func buffer(bytes: UnsafeRawBufferPointer) -> MTLBuffer? {
        guard let base = bytes.baseAddress, bytes.count > 0 else { return nil }
        return device.makeBuffer(bytes: base, length: bytes.count, options: .storageModeShared)
    }

    /// Dispatches `repeats` copies of a 1-D compute pass and waits.
    /// Returns average GPU seconds per dispatch (0 if the driver reports no timing).
    @discardableResult
    public func run(
        _ pso: MTLComputePipelineState,
        buffers: [(buffer: MTLBuffer, index: Int)] = [],
        constants: [(value: UInt32, index: Int)] = [],
        threads: Int,
        repeats: Int = 1
    ) throws -> Double {
        try run(
            pso,
            buffers: buffers.map { ($0.buffer, 0, $0.index) },
            constants: constants,
            threads: threads,
            repeats: repeats
        )
    }

    /// Same as `run`, with per-buffer byte offsets.
    @discardableResult
    public func run(
        _ pso: MTLComputePipelineState,
        buffers: [(buffer: MTLBuffer, offset: Int, index: Int)],
        constants: [(value: UInt32, index: Int)] = [],
        threads: Int,
        repeats: Int = 1
    ) throws -> Double {
        let width = max(pso.threadExecutionWidth, 1)
        let group = min(pso.maxTotalThreadsPerThreadgroup, width)
        return try encode(
            pso, buffers: buffers, constants: constants,
            grid: MTLSize(width: threads, height: 1, depth: 1),
            groupSize: MTLSize(width: group, height: 1, depth: 1),
            repeats: repeats
        )
    }

    /// Dispatches `groups` threadgroups of `threadsPerGroup` threads each.
    @discardableResult
    public func runGroups(
        _ pso: MTLComputePipelineState,
        buffers: [(buffer: MTLBuffer, index: Int)] = [],
        constants: [(value: UInt32, index: Int)] = [],
        groups: Int,
        threadsPerGroup: Int,
        repeats: Int = 1
    ) throws -> Double {
        try runGroups(
            pso,
            buffers: buffers.map { ($0.buffer, 0, $0.index) },
            constants: constants,
            groups: groups,
            threadsPerGroup: threadsPerGroup,
            repeats: repeats
        )
    }

    /// Same as `runGroups`, with per-buffer byte offsets.
    @discardableResult
    public func runGroups(
        _ pso: MTLComputePipelineState,
        buffers: [(buffer: MTLBuffer, offset: Int, index: Int)],
        constants: [(value: UInt32, index: Int)] = [],
        groups: Int,
        threadsPerGroup: Int,
        repeats: Int = 1
    ) throws -> Double {
        try encode(
            pso, buffers: buffers, constants: constants,
            grid: MTLSize(width: threadsPerGroup, height: 1, depth: 1),
            groupSize: MTLSize(width: threadsPerGroup, height: 1, depth: 1),
            repeats: repeats,
            threadgroupCount: groups
        )
    }

    /// Starts recording dispatches into a single command buffer. While a
    /// batch is open, `run` only encodes and returns 0; `endBatch` submits
    /// and waits. Lets a whole forward pass use one CPU round-trip.
    public func beginBatch() throws {
        guard batchEncoder == nil else { return }
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw MetalEngineError.commandBufferFailed
        }
        batchCommandBuffer = cb
        batchEncoder = enc
    }

    /// Ends the open batch, submits it and waits. Returns GPU seconds.
    @discardableResult
    public func endBatch() throws -> Double {
        guard let cb = batchCommandBuffer, let enc = batchEncoder else { return 0 }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        batchEncoder = nil
        batchCommandBuffer = nil
        if let error = cb.error { throw error }
        let seconds = cb.gpuEndTime - cb.gpuStartTime
        return seconds > 0 ? seconds : 0
    }

    private var batchEncoder: MTLComputeCommandEncoder?
    private var batchCommandBuffer: MTLCommandBuffer?

    private func encode(
        _ pso: MTLComputePipelineState,
        buffers: [(buffer: MTLBuffer, offset: Int, index: Int)],
        constants: [(value: UInt32, index: Int)],
        grid: MTLSize,
        groupSize: MTLSize,
        repeats: Int,
        threadgroupCount: Int? = nil
    ) throws -> Double {
        if let enc = batchEncoder {
            try encodeOps(
                pso, buffers: buffers, constants: constants,
                grid: grid, groupSize: groupSize, repeats: repeats,
                threadgroupCount: threadgroupCount, into: enc
            )
            return 0
        }
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw MetalEngineError.commandBufferFailed
        }
        try encodeOps(
            pso, buffers: buffers, constants: constants,
            grid: grid, groupSize: groupSize, repeats: repeats,
            threadgroupCount: threadgroupCount, into: enc
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        let gpuSeconds = cb.gpuEndTime - cb.gpuStartTime
        return gpuSeconds > 0 ? gpuSeconds / Double(max(repeats, 1)) : 0
    }

    private func encodeOps(
        _ pso: MTLComputePipelineState,
        buffers: [(buffer: MTLBuffer, offset: Int, index: Int)],
        constants: [(value: UInt32, index: Int)],
        grid: MTLSize,
        groupSize: MTLSize,
        repeats: Int,
        threadgroupCount: Int?,
        into enc: MTLComputeCommandEncoder
    ) throws {
        enc.setComputePipelineState(pso)
        for (buffer, offset, index) in buffers {
            enc.setBuffer(buffer, offset: offset, index: index)
        }
        for (value, index) in constants {
            var v = value
            enc.setBytes(&v, length: MemoryLayout<UInt32>.size, index: index)
        }
        for _ in 0..<max(repeats, 1) {
            if let groups = threadgroupCount {
                enc.dispatchThreadgroups(
                    MTLSize(width: groups, height: 1, depth: 1),
                    threadsPerThreadgroup: groupSize
                )
            } else {
                enc.dispatchThreads(grid, threadsPerThreadgroup: groupSize)
            }
        }
    }
}

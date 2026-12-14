import Foundation
import Metal

// Only the prepared single-stream loop uses this adapter in the benchmark copy.
// No two GPU submissions overlap. The CPU prepares one step ahead of the GPU.
final class SubmissionQueue {
    private final class Slot {
        let allocator: MTL4CommandAllocator
        let commands: MTL4CommandBuffer
        let bindings: MTL4ArgumentTable
        let constants: MTLBuffer
        var cursor = 0

        init(_ device: MTLDevice) throws {
            let desc = MTL4ArgumentTableDescriptor()
            desc.maxBufferBindCount = 31
            desc.initializeBindings = true
            bindings = try device.makeArgumentTable(descriptor: desc)
            guard let a = device.makeCommandAllocator(), let b = device.makeCommandBuffer(),
                  let c = device.makeBuffer(length: 128 * 1024, options: .storageModeShared)
            else { throw MetalEngineError.commandBufferFailed }
            allocator = a
            commands = b
            constants = c
        }
    }

    private let queue: MTL4CommandQueue
    private let residency: MTLResidencySet
    private let slots: [Slot]
    private var index = 0
    private var encoder: MTL4ComputeCommandEncoder?
    private var dispatches = 0
    // Most slots bind identical buffers each step. Validate identity before
    // reusing a GPU address. Retain all encountered allocations for this fixture.
    private var resident = [ObjectIdentifier: MTLBuffer]()
    private var previous = [(ObjectIdentifier, UInt64)]()
    private var bindingIndex = 0
    private var dirty = true

    init(_ device: MTLDevice) throws {
        guard let q = device.makeMTL4CommandQueue() else { throw MetalEngineError.noCommandQueue }
        queue = q
        slots = try [Slot(device), Slot(device)]
        residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        for s in slots { residency.addAllocation(s.constants) }
        queue.addResidencySet(residency)
    }

    func begin() throws {
        precondition(encoder == nil)
        let slot = slots[index]
        slot.allocator.reset()
        slot.cursor = 0
        slot.commands.beginCommandBuffer(allocator: slot.allocator)
        guard let enc = slot.commands.makeComputeCommandEncoder() else {
            throw MetalEngineError.commandBufferFailed
        }
        enc.setArgumentTable(slot.bindings)
        encoder = enc
        bindingIndex = 0
        dispatches = 0
    }

    func encode(_ pipeline: MTLComputePipelineState, _ buffers: [(MTLBuffer, Int, Int)],
                _ constants: [(UInt32, Int)], _ grid: MTLSize, _ size: MTLSize, _ groups: Int?) {
        let enc = encoder!, slot = slots[index]
        if dispatches > 0 {
            enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
        }
        dispatches += 1
        enc.setComputePipelineState(pipeline)
        for (buffer, offset, binding) in buffers {
            let id = ObjectIdentifier(buffer)
            if bindingIndex == previous.count {
                previous.append((id, buffer.gpuAddress))
                register(id, buffer)
            } else if previous[bindingIndex].0 != id {
                previous[bindingIndex] = (id, buffer.gpuAddress)
                register(id, buffer)
            }
            slot.bindings.setAddress(previous[bindingIndex].1 + UInt64(offset), index: binding)
            bindingIndex += 1
        }
        for (value, binding) in constants {
            precondition(slot.cursor + 16 <= slot.constants.length)
            slot.constants.contents().storeBytes(of: value, toByteOffset: slot.cursor, as: UInt32.self)
            slot.bindings.setAddress(slot.constants.gpuAddress + UInt64(slot.cursor), index: binding)
            slot.cursor += 16
        }
        if let groups {
            enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: size)
        } else {
            enc.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: size)
        }
    }

    private func register(_ id: ObjectIdentifier, _ buffer: MTLBuffer) {
        if resident[id] == nil {
            resident[id] = buffer
            residency.addAllocation(buffer)
            dirty = true
        }
    }

    func discard() {
        guard let encoder else { return }
        encoder.endEncoding()
        slots[index].commands.endCommandBuffer()
        self.encoder = nil
    }

    func submit() -> Completion {
        precondition(encoder != nil && dispatches > 0)
        discard()
        if dirty { residency.commit(); dirty = false }
        let feedback = Feedback()
        let options = MTL4CommitOptions()
        options.addFeedbackHandler { feedback.finish($0.gpuStartTime, $0.gpuEndTime, $0.error) }
        queue.commit([slots[index].commands], options: options)
        index = 1 - index
        return .callback(feedback)
    }
}

// One writer from the driver callback, one reader after the semaphore signals.
final class Feedback: @unchecked Sendable {
    private let done = DispatchSemaphore(value: 0)
    private var times = (0.0, 0.0)
    private var error: Error?

    func finish(_ start: Double, _ end: Double, _ failure: Error?) {
        times = (start, end)
        error = failure
        done.signal()
    }

    func wait() throws -> (Double, Double) {
        done.wait()
        if let error { throw error }
        return times
    }
}

enum Completion {
    case legacy(MTLCommandBuffer)
    case callback(Feedback)

    func wait() throws -> (Double, Double) {
        switch self {
        case .legacy(let command):
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            return (command.gpuStartTime, command.gpuEndTime)
        case .callback(let feedback):
            return try feedback.wait()
        }
    }
}

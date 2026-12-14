
// Appended to LFM3GPU.swift in the experimental build for private helper access.
extension LFM3GPUModel {
    func decodeResident(
        from id: Int, session: LFM3Session, limit: Int,
        suppressing: [UInt32], stop: Set<Int>, onToken: (Int) throws -> Void
    ) throws {
        precondition(session.engine === self && (0..<config.vocabSize).contains(id))
        guard limit >= 0, limit <= session.maxContext - session.position else {
            throw MetalEngineError.contextLimitExceeded(session.maxContext)
        }
        lastGPUSeconds = 0
        guard limit > 0 else { return }
        // One unused KV append must never evict a visible sliding-window row.
        precondition(Int(session.slidingCacheMask) >= config.slidingWindow)
        guard let input = ctx.buffer([UInt32(id)]) else { throw MetalEngineError.commandBufferFailed }
        let winners = try (0..<2).map { _ in try buffer([0, -1]) }
        var spare = try session.convHistory.map { original -> MTLBuffer? in
            guard let original else { return nil }
            guard let copy = ctx.device.makeBuffer(length: original.length, options: .storageModeShared)
            else { throw MetalEngineError.commandBufferFailed }
            return copy
        }
        perOp = false
        ctx.native?.lookahead = true
        defer {
            ctx.discardBatch()
            ctx.native?.lookahead = false
            session.nextHistory = nil
        }
        let origin = session.position
        func enqueue(_ step: Int) throws -> Completion {
            // Encode absolute KV positions without publishing speculative progress.
            let accepted = session.position
            session.position = origin + step
            defer { session.position = accepted }
            session.nextHistory = spare
            _ = try prepareToken(step == 0 ? input : winners[1-step%2], session, suppressing,
                                 fromWinner: step > 0, into: winners[step%2])
            session.nextHistory = nil
            let start = DispatchTime.now().uptimeNanoseconds
            let command = try ctx.submitDecode()
            ctx.submitNS += DispatchTime.now().uptimeNanoseconds - start
            swap(&session.convHistory, &spare)
            return command
        }
        var current = try enqueue(0)
        for step in 0..<limit {
            let pending: Result<Completion?, Error> = Result {
                step+1 < limit ? try enqueue(step+1) : nil
            }
            let id: Int
            do {
                let times = try current.wait()
                session.position = origin + step + 1
                ctx.gpuTimes.append(times)
                lastGPUSeconds += times.1 - times.0
                id = Int(winners[step%2].contents().load(fromByteOffset: 4, as: Float.self))
                if id >= 0 { try onToken(id) }
            } catch {
                if case .success(let extra?) = pending { try drain(extra) }
                throw error
            }
            guard let extra = try pending.get() else { return }
            if id < 0 || stop.contains(id) {
                try drain(extra)
                return
            }
            current = extra
        }

        func drain(_ extra: Completion) throws {
            _ = try extra.wait()
            // Restored history is exactly the current step's output. The next
            // forward overwrites the discarded KV position before reading it.
            swap(&session.convHistory, &spare)
        }
    }
}

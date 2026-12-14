extension LFM3AudioEncoder {
    final class Stream {
        private let encoder: LFM3AudioEncoder
        private let frontend: LFM3AudioFrontend
        private var state = AudioState()
        let rate: Int
        let chunk: Int
        let expectedTokens: Int?
        private var source = [Float](), consumed = 0, produced = 0
        private var pending = [Float](), halo = [Float]()
        private(set) var frames = 0
        private var downsampled = [Float]()
        private(set) var output = [Float]()
        private var closed = false
        var checkpoint: ((LFM3AudioFeatures) -> Void)?

        // A known duration permits exactly the same CPU/GPU choice as offline.
        // For unknown duration, cap the experiment at 256 encoder tokens and
        // defer the choice until either 64 rows are final or input ends.
        init(
            _ encoder: LFM3AudioEncoder, _ frontend: LFM3AudioFrontend,
            rate: Int, chunk: Int, expectedTokens: Int?
        ) {
            self.encoder = encoder
            self.frontend = frontend
            self.rate = rate
            self.chunk = chunk
            self.expectedTokens = expectedTokens
        }

        func push(_ samples: ArraySlice<Float>, end: Bool = false) throws {
            guard !closed else { throw LFM3TranscriptionStream.Failure.closed }
            closed = end
            if rate == 16000 {
                pending.append(contentsOf: samples)
                produced += samples.count
            } else {
                source.append(contentsOf: samples)
                let total = consumed + source.count
                let limit = Int(Double(total) * 16000 / Double(rate))
                while produced < limit {
                    let pos = Double(produced) * Double(rate) / 16000
                    let j = Int(pos) - consumed
                    if !end && j + 1 >= source.count { break }
                    let a = source[j]
                    let b = source[min(j + 1, source.count - 1)]
                    pending.append(a + (b - a) * Float(pos - Double(Int(pos))))
                    produced += 1
                }
                let next = Int(Double(produced) * Double(rate) / 16000)
                source.removeFirst(min(next - consumed, source.count))
                consumed = total - source.count
            }
            let totalFrames = LFM3AudioFrontend.frames(samples: produced)
            if expectedTokens == nil && totalFrames > 256 * 8 { throw MetalEngineError.unsupportedLongContext }
            let width = chunk * 8
            while pending.count >= width * 160 + 240 {
                try emit(frames: width, final: false)
            }
            if end && totalFrames > frames { try emit(frames: totalFrames - frames, final: true) }
            if end { try drain(final: true) }
        }

        private func emit(frames n: Int, final: Bool) throws {
            // Each nonfinal call owns n frames. Retain 240 overlapping samples.
            let clip = Array(pending.prefix(n * 160 + 240))
            let f = frontend.extract(samples: clip)
            precondition(f.frames == n)
            checkpoint?(f)
            if !final { pending.removeFirst(n * 160) }
            // Three stride-2, centered width-3 kernels see frames 8t-7...8t+7.
            // Prepend eight real frames for alignment and drop their output.
            let skip = halo.isEmpty ? 0 : 1
            var mels = [Float]()
            var next = [Float]()
            mels.reserveCapacity((n + 8 * skip) * 128)
            for m in 0..<128 {
                if skip == 1 { mels += halo[m * 8..<(m + 1) * 8] }
                mels += f.data[m * n..<(m + 1) * n]
                if !final { next += f.data[(m + 1) * n - 8..<(m + 1) * n] }
            }
            halo = next
            frames += n
            let ds = try encoder.downsample(mels, melBins: 128, frames: n + 8 * skip)
            downsampled += ds.values.dropFirst(skip * encoder.config.hidden)
            try drain(final: final)
        }

        // Short previews can run before the backend is known. They must never
        // mutate the causal state used for the final clip.
        var availableTokens: Int { downsampled.count / encoder.config.hidden }

        func preview() throws -> [Float] {
            if !output.isEmpty { return output }
            return try encoder.encode((downsampled, availableTokens), using: nil).values
        }

        private func drain(final: Bool) throws {
            let available = availableTokens
            let count = available - state.position
            if count == 0 { return }
            if expectedTokens == nil && available < 64 && !final { return }
            let gpu = encoder.accelerator(for: expectedTokens ?? available)
            // A lone final row would switch Accelerate from SGEMM to SGEMV.
            // Discard the causal padding row so the reduction matches a whole clip.
            let pad = final && count == 1 && state.position > 0
            var rows = Array(downsampled.dropFirst(state.position * encoder.config.hidden))
            if pad { rows += Array(repeating: 0, count: encoder.config.hidden) }
            do {
                let encoded = try encoder.encode((rows, pad ? 2 : count), using: gpu, state: state)
                output += encoded.values.prefix(count * encoder.config.outputSize)
                if pad { state.position -= 1 }
            } catch where gpu != nil {
                // A failed Metal call may have partially advanced several layers.
                // Replay the bounded FP32 downsampler output from position zero.
                encoder.disableAccelerator()
                state = AudioState()
                output = try encoder.encode((downsampled, available), using: nil, state: state).values
            }
        }
    }
}

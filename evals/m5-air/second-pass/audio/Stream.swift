// Appended to AudioEncoder.swift only in the isolated experimental build.
extension LFM3AudioEncoder {
  final class Stream {
    let encoder: LFM3AudioEncoder
    let frontend: LFM3AudioFrontend
    let state = AudioState()
    let rate: Int
    let chunk: Int
    let tier: Bool?
    var source = [Float](), consumed = 0, produced = 0
    var pending = [Float](), halo = [Float](), frames = 0
    var downsampled = [Float]()
    var output = [Float]()
    var closed = false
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
      self.tier = expectedTokens.map { (64...256).contains($0) }
    }

    func push(_ samples: ArraySlice<Float>, end: Bool = false) throws {
      precondition(!closed)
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
      if tier == nil && totalFrames > 256 * 8 { throw MetalEngineError.unsupportedLongContext }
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

    private func drain(final: Bool) throws {
      let count = downsampled.count / encoder.config.hidden
      if count == 0 { return }
      let available = state.position + count
      if tier == nil && available < 64 && !final { return }
      var gpu: AudioTensorOps?
      if tier ?? (available >= 64) {
        if encoder.tensorOps == nil { encoder.tensorOps = try AudioTensorOps(store: encoder.store) }
        gpu = encoder.tensorOps
      }
      // A single final row changes Accelerate's reduction order. With prior
      // rows the whole clip used SGEMM. Pad only this final invocation and
      // discard the extra causal row, which cannot affect earlier positions.
      let pad = final && count == 1 && state.position > 0
      if pad { downsampled += Array(repeating: 0, count: encoder.config.hidden) }
      let encoded = try encoder.encode((downsampled, pad ? 2 : count), using: gpu, state: state)
      output += encoded.values.prefix(count * encoder.config.outputSize)
      if pad { state.position -= 1 }
      downsampled.removeAll(keepingCapacity: true)
    }
  }
}

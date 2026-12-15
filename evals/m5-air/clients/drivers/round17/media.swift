import Foundation
import MetalEngine
import Darwin

struct Test: Decodable {
    struct Image: Decodable { let png: String }
    let name: String
    let mode: String
    let ids: [Int]
    let image: Image?
    let wave: String?
    let limit: Int
    let repeats: Int
}
struct Sample: Encodable {
    let name: String
    let trial: Int
    let input: Int
    let imageTokens: Int
    let audioTokens: Int
    let audioAndImageMS: Double
    let ttft: Double?
    let completion: Double
    let decode: Double?
    let peakMB: Double
    let generated: [Int]
    let eos: Bool
    let guardedSilence: Bool
    let thermalState: Int
}

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }
func peak() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let rc = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return rc == KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak) / 1e6 : 0
}

let args = CommandLine.arguments
let cases = try JSONDecoder().decode([Test].self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
let warm = cases.last!
var test = warm
var picture = try test.image.map { try Data(contentsOf: URL(fileURLWithPath: $0.png)) }
var speech = try test.wave.map { try Data(contentsOf: URL(fileURLWithPath: $0)) }
let audioFrontend = LFM3AudioFrontend()
let stop: Set<Int> = [124900,125014]
let suppressed: [UInt32] = speech == nil ? [] : [124899,125012,125015,125032]

func printSample(_ row: Sample) throws {
    var data = try JSONEncoder().encode(row)
    data.append(10)
    try FileHandle.standardOutput.write(contentsOf: data)
}

// Mirror the built-in transcription CLI. A deliberate exact-zero guard is
// scored as abstention and has no model first-token measurement.
if test.mode == "asr", let speech {
    let start = now()
    let (_, _, silent) = try LFM3AudioFrontend.decodeWAVWithSilence(speech)
    if silent {
        try printSample(.init(name: test.name, trial: 0, input: 0, imageTokens: 0, audioTokens: 0,
                              audioAndImageMS: 0, ttft: nil, completion: now()-start, decode: nil,
                              peakMB: peak(), generated: [], eos: true, guardedSilence: true,
                              thermalState: ProcessInfo.processInfo.thermalState.rawValue))
        exit(0)
    }
}

let store = try OllamaModel(name: "lfm3-omni:latest")
let ctx = try MetalContext()
let reduced = args.contains("reduced")
let decoder = try LFM3GPUModel(leanFrom: store, ctx: ctx, quantizedHead: reduced)
let encoder = LFM3AudioEncoder(store: store)
let vision = LFM3VisionGPUModel(store: store, ctx: ctx)
typealias Encoded = (values: [Float], tokens: Int)

@MainActor func encodeImage(_ data: Data) throws -> Encoded {
    let image = try LFM3ImagePreprocess.decodeRGB(data)
    let prepared = LFM3ImagePreprocess.prepare(rgb: image.rgb, width: image.width, height: image.height)
    let values = try vision.forward(pixels: prepared.pixels, height: prepared.gridHeight, width: prepared.gridWidth)
    return (values, prepared.tokens)
}

@MainActor func evaluate(_ trial: Int) throws -> Sample {
    let start = now()
    var audio: Encoded?
    var image: Encoded?
    if let speech {
        let (samples, rate, _) = try LFM3AudioFrontend.decodeWAVWithSilence(speech)
        let mono = LFM3AudioFrontend.resample(samples, from: rate, to: LFM3AudioFrontend.sampleRate)
        let feats = audioFrontend.extract(samples: mono)
        if let picture {
            let both = try encoder.forward(features: feats.data, melBins: LFM3AudioFrontend.melBins, frames: feats.frames) {
                try encodeImage(picture)
            }
            audio = both.audio
            image = both.other
        } else {
            audio = try encoder.forward(features: feats.data, melBins: LFM3AudioFrontend.melBins, frames: feats.frames)
        }
    } else if let picture {
        image = try encodeImage(picture)
    }
    let finishedMedia = now()
    var tokens: [Int] = []
    var spans: [MediaFeatures.Span] = []
    for id in test.ids {
        let payload: Encoded? = id == 125031 ? audio : (id == 125030 ? image : nil)
        if let payload {
            spans.append(.init(startRow: tokens.count+1, rows: payload.tokens, values: payload.values))
            tokens.append(125009)
            tokens.append(contentsOf: repeatElement(id,count:payload.tokens))
            tokens.append(125010)
        } else {
            tokens.append(id)
        }
    }
    let precision: LFM3Session.FullAttentionCache = reduced ? .int8 : .float32
    let session = try LFM3Session(engine: decoder, maxContext: 4096, fullAttentionCache: precision)
    func pick(_ ids: [Int], media: MediaFeatures? = nil) throws -> Int {
        Int(try decoder.forward(tokenIDs: ids, session: session, argmaxOnly: true, media: media, suppressing: suppressed)[0])
    }
    var token = try pick(tokens,media: spans.isEmpty ? nil : MediaFeatures(spans: spans))
    let first = now()
    let limit = trial < 0 ? 2 : test.limit
    var out: [Int] = []
    var last = first
    while token >= 0 && !stop.contains(token) && out.count < limit {
        out.append(token)
        last = now()
        if out.count < limit { token = try pick([token]) }
    }
    return .init(name: test.name,trial:trial,input:tokens.count,imageTokens:image?.tokens ?? 0,
                 audioTokens:audio?.tokens ?? 0,audioAndImageMS:finishedMedia-start,ttft:first-start,
                 completion:now()-start,decode:out.count > 1 ? Double(out.count-1)*1000/(last-first) : nil,
                 peakMB:peak(),generated:out,eos:stop.contains(token),guardedSilence:false,
                 thermalState:ProcessInfo.processInfo.thermalState.rawValue)
}

try printSample(evaluate(-1))
test = cases.first(where: { $0.name == args[2] })!
picture = try test.image.map { try Data(contentsOf: URL(fileURLWithPath: $0.png)) }
speech = try test.wave.map { try Data(contentsOf: URL(fileURLWithPath: $0)) }
if args.contains("sync") { print("ready"); fflush(nil); _ = readLine() }
for trial in 0..<test.repeats { try printSample(evaluate(trial)) }

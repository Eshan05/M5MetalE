import Foundation

public enum SafetensorsError: Error, CustomStringConvertible {
    case tensorNotFound(String)
    case badHeader
    case shortRead
    case manifestNotFound(String)

    public var description: String {
        switch self {
        case .tensorNotFound(let n): "Tensor \(n) not found"
        case .badHeader: "Malformed safetensors header"
        case .shortRead: "Unexpected end of file"
        case .manifestNotFound(let p): "Ollama manifest not found: \(p)"
        }
    }
}

/// A safetensors blob: 8-byte little-endian header length, JSON header, then data.
/// Tensor payloads are read on demand, so opening a blob is cheap.
public final class SafetensorsFile {
    public struct Info {
        public let dtype: String
        public let shape: [Int]
        public let start: Int
        public let end: Int
    }

    private let url: URL
    private let dataStart: Int
    public let infos: [String: Info]

    public init(url: URL) throws {
        self.url = url
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let lengthBytes = try handle.read(upToCount: 8), lengthBytes.count == 8 else {
            throw SafetensorsError.badHeader
        }
        let headerLength = lengthBytes.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        guard let headerData = try handle.read(upToCount: Int(headerLength)),
              headerData.count == Int(headerLength) else {
            throw SafetensorsError.badHeader
        }
        guard let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw SafetensorsError.badHeader
        }
        var parsed: [String: Info] = [:]
        for (name, value) in json where name != "__metadata__" {
            guard let entry = value as? [String: Any],
                  let dtype = entry["dtype"] as? String,
                  let shape = (entry["shape"] as? [NSNumber])?.map({ $0.intValue }),
                  let offsets = (entry["data_offsets"] as? [NSNumber])?.map({ $0.intValue }),
                  offsets.count == 2 else {
                throw SafetensorsError.badHeader
            }
            parsed[name] = Info(dtype: dtype, shape: shape, start: offsets[0], end: offsets[1])
        }
        self.infos = parsed
        self.dataStart = 8 + Int(headerLength)
    }

    public func tensor(named name: String) throws -> (dtype: String, shape: [Int], data: Data) {
        guard let info = infos[name] else { throw SafetensorsError.tensorNotFound(name) }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        try handle.seek(toOffset: UInt64(dataStart + info.start))
        guard let data = try handle.read(upToCount: info.end - info.start),
              data.count == info.end - info.start else {
            throw SafetensorsError.shortRead
        }
        return (info.dtype, info.shape, data)
    }
}

/// Resolves tensor names to blob files through an Ollama manifest.
public struct OllamaModel: Sendable {
    public let manifestURL: URL
    public let tensorURLs: [String: URL]

    public init(name: String, modelsRoot: URL? = nil) throws {
        let env = ProcessInfo.processInfo.environment["OLLAMA_MODELS"]
        let root = modelsRoot ?? URL(fileURLWithPath: env ?? (NSHomeDirectory() + "/.ollama/models"))
        let parts = name.split(separator: ":", maxSplits: 1)
        let repo = String(parts[0])
        let tag = parts.count > 1 ? String(parts[1]) : "latest"
        manifestURL = root
            .appendingPathComponent("manifests/registry.ollama.ai/library/\(repo)/\(tag)")
        let blobs = root.appendingPathComponent("blobs")
        let data: Data
        do {
            data = try Data(contentsOf: manifestURL)
        } catch {
            throw SafetensorsError.manifestNotFound(manifestURL.path)
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let layers = json["layers"] as? [[String: Any]] else {
            throw SafetensorsError.badHeader
        }
        var urls: [String: URL] = [:]
        for layer in layers {
            guard let n = layer["name"] as? String, let digest = layer["digest"] as? String else { continue }
            let hex = digest.split(separator: ":").last.map(String.init) ?? digest
            urls[n] = blobs.appendingPathComponent("sha256-\(hex)")
        }
        tensorURLs = urls
    }

    public func open(_ tensorName: String) throws -> SafetensorsFile {
        guard let url = tensorURLs[tensorName] else {
            throw SafetensorsError.tensorNotFound(tensorName)
        }
        return try SafetensorsFile(url: url)
    }

    /// Raw bytes of a manifest entry (e.g. `config.json`, which is not safetensors).
    public func rawData(_ name: String) throws -> Data {
        guard let url = tensorURLs[name] else {
            throw SafetensorsError.tensorNotFound(name)
        }
        return try Data(contentsOf: url)
    }

    public func url(_ name: String) throws -> URL {
        guard let url = tensorURLs[name] else {
            throw SafetensorsError.tensorNotFound(name)
        }
        return url
    }
}

/// Read-only, memory-mapped safetensors blob. Tensor bytes are borrowed
/// from the mapping, so multi-hundred-MB weights never need a heap copy.
public final class MappedSafetensors {
    public struct Info {
        public let dtype: String
        public let shape: [Int]
        public let start: Int
        public let end: Int
    }

    private let data: Data
    private let dataStart: Int
    public let infos: [String: Info]

    public init(url: URL) throws {
        data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count >= 8 else { throw SafetensorsError.badHeader }
        let headerLength = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        guard data.count >= 8 + Int(headerLength) else { throw SafetensorsError.badHeader }
        let headerData = data.subdata(in: 8..<(8 + Int(headerLength)))
        guard let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw SafetensorsError.badHeader
        }
        var parsed: [String: Info] = [:]
        for (name, value) in json where name != "__metadata__" {
            guard let entry = value as? [String: Any],
                  let dtype = entry["dtype"] as? String,
                  let shape = (entry["shape"] as? [NSNumber])?.map({ $0.intValue }),
                  let offsets = (entry["data_offsets"] as? [NSNumber])?.map({ $0.intValue }),
                  offsets.count == 2 else {
                throw SafetensorsError.badHeader
            }
            parsed[name] = Info(dtype: dtype, shape: shape, start: offsets[0], end: offsets[1])
        }
        infos = parsed
        dataStart = 8 + Int(headerLength)
    }

    public func info(_ name: String) throws -> Info {
        guard let info = infos[name] else { throw SafetensorsError.tensorNotFound(name) }
        return info
    }

    func fileOffset(_ info: Info) -> Int { dataStart + info.start }

    /// Borrowed bytes of one tensor; valid only inside `body`.
    public func withTensor<T>(
        _ name: String, _ body: (Info, UnsafeRawBufferPointer) throws -> T
    ) throws -> T {
        let info = try info(name)
        return try data.withUnsafeBytes { raw in
            let start = dataStart + info.start
            let slice = UnsafeRawBufferPointer(rebasing: raw[start..<(dataStart + info.end)])
            return try body(info, slice)
        }
    }
}

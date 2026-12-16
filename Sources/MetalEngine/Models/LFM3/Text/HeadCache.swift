import CryptoKit
import Darwin
import Foundation
import Metal

/// Opt-in, disposable copy of the deterministic NVFP4 output projection.
/// The original BF16 embedding is still used for input tokens.
struct HeadCache {
    private let url: URL
    private let packedBytes: Int
    private let scaleBytes: Int
    private let key: String

    init?(file: URL, rows: Int, cols: Int) {
        guard let setting = ProcessInfo.processInfo.environment["METALENGINE_HEAD_CACHE"],
              file.lastPathComponent.wholeMatch(of: /sha256-[a-f0-9]{64}/) != nil,
              rows > 0, cols > 0, cols.isMultiple(of: 16), rows <= Int.max / cols else { return nil }
        let dir: URL
        if setting == "1" {
            guard let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else { return nil }
            dir = caches.appendingPathComponent("MetalEngine/heads", isDirectory: true)
        } else if setting.hasPrefix("/") {
            dir = URL(fileURLWithPath: setting, isDirectory: true)
        } else {
            return nil
        }
        packedBytes = rows * cols / 2
        scaleBytes = rows * cols / 16
        var source = stat()
        guard packedBytes.isMultiple(of: Int(getpagesize())), stat(file.path, &source) == 0 else { return nil }
        // Bump the format for any change in quantization, packing or scale encoding.
        let name = "nvfp4-v1-\(rows)x\(cols)-\(file.lastPathComponent)"
        url = dir.appendingPathComponent(name)
        // The store names blobs by SHA-256. Also invalidate an in-place edit or replacement.
        key = "\(name):\(source.st_ino):\(source.st_size):\(source.st_mtimespec.tv_sec):\(source.st_mtimespec.tv_nsec)"
    }

    func read(_ ctx: MetalContext) -> (MTLBuffer, MTLBuffer, MTLBuffer)? {
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        var info = stat()
        let payload = packedBytes + scaleBytes
        let trailer = MemoryLayout<Float>.size + SHA256.byteCount
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
              info.st_uid == geteuid(), info.st_mode & 0o077 == 0,
              info.st_size == payload + trailer,
              let packed = ctx.mappedTensor(fd: fd, offset: 0, bytes: packedBytes, alignment: 4),
              let scales = ctx.mappedTensor(fd: fd, offset: packedBytes, bytes: scaleBytes, alignment: 1)
        else { return nil }

        var tail = [UInt8](repeating: 0, count: trailer)
        guard pread(fd, &tail, trailer, off_t(payload)) == trailer else { return nil }
        var hash = SHA256()
        hash.update(data: Data(key.utf8))
        hash.update(bufferPointer: UnsafeRawBufferPointer(start: packed.buffer.contents(), count: packedBytes))
        hash.update(bufferPointer: UnsafeRawBufferPointer(start: scales.buffer.contents(), count: scaleBytes))
        hash.update(data: tail.prefix(MemoryLayout<Float>.size))
        let scale = tail.withUnsafeBytes { $0.loadUnaligned(as: Float.self) }
        guard hash.finalize().elementsEqual(tail.suffix(SHA256.byteCount)),
              scale.isFinite, scale > 0, let global = ctx.buffer([scale]) else { return nil }
        return (packed.buffer, scales.buffer, global)
    }

    func write(_ buffers: (MTLBuffer, MTLBuffer, MTLBuffer)) throws {
        let dir = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let temp = dir.appendingPathComponent(UUID().uuidString)
        let fd = open(temp.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return }
        let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { unlink(temp.path) }
        var hash = SHA256()
        hash.update(data: Data(key.utf8))
        func append(_ bytes: UnsafeRawBufferPointer) throws {
            hash.update(bufferPointer: bytes)
            try file.write(contentsOf: bytes)
        }
        try append(.init(start: buffers.0.contents(), count: packedBytes))
        try append(.init(start: buffers.1.contents(), count: scaleBytes))
        try append(.init(start: buffers.2.contents(), count: MemoryLayout<Float>.size))
        try file.write(contentsOf: Data(hash.finalize()))
        try file.close()
        // Publish only a complete file. Existing workers retain their original mappings.
        _ = rename(temp.path, url.path)
    }
}

import Foundation
import MetalEngine

private struct EmbeddingInput: Decodable {
    let text: String?
    let texts: [String]?
    let image: Data?
}

private struct EmbeddingOutput: Encodable {
    let embedding: [Float]
    let tokens: Int
}

private func respond(_ data: Data, model: EmbeddingGemma, output: FileHandle) throws {
    try autoreleasepool {
        do {
            let input = try JSONDecoder().decode(EmbeddingInput.self, from: data)
            let json: Data
            if let texts = input.texts {
                let rows = try model.embedTexts(texts)
                json = try JSONEncoder().encode(rows.map { EmbeddingOutput(embedding: $0.vector, tokens: $0.tokens) })
            } else {
                let result = try model.embed(input.text ?? "", image: input.image)
                json = try JSONEncoder().encode(EmbeddingOutput(embedding: result.vector, tokens: result.tokens))
            }
            try output.write(contentsOf: Data("done ".utf8) + json + Data([10]))
        } catch MetalEngineError.contextLimitExceeded {
            try output.write(contentsOf: Data("error Input exceeds 8192 tokens or text byte limit\n".utf8))
        } catch EmbeddingGemma.Failure.invalidImage {
            try output.write(contentsOf: Data("error Invalid or oversized image\n".utf8))
        } catch EmbeddingGemma.Failure.emptyInput {
            try output.write(contentsOf: Data("error Missing input\n".utf8))
        }
    }
}

func runEmbeddingWorker() throws {
    let model = try EmbeddingGemma()
    let output = FileHandle.standardOutput
    output.write(Data("ready\n".utf8))
    guard let value = ProcessInfo.processInfo.environment["METALENGINE_QUERY_FD"],
          let fd = Int32(value), fd > 2 else {
        while let line = readLine() { try respond(Data(line.utf8), model: model, output: output) }
        return
    }

    // The parent has at most one outstanding message on each channel.
    // Service on the encoder's owning thread, never recursively during a query.
    let queries = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    func query() throws {
        var data = Data()
        repeat {
            let bytes = queries.availableData
            guard !bytes.isEmpty,
                  data.count + bytes.count <= 16384 else { throw CocoaError(.fileReadCorruptFile) }
            data.append(bytes)
        } while data.last != 10
        try respond(data, model: model, output: queries)
    }
    var fds = [pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0),
               pollfd(fd: fd, events: Int16(POLLIN), revents: 0)]
    while true {
        if poll(&fds, 2, -1) < 0 {
            if errno == EINTR { continue }
            throw CocoaError(.fileReadUnknown)
        }
        if fds[0].revents != 0 {
            guard let line = readLine() else { return }
            model.serviceQuery = { [unowned model] in
                var p = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                guard poll(&p, 1, 0) > 0 else { return }
                let resume = model.serviceQuery
                model.serviceQuery = nil
                defer { model.serviceQuery = resume }
                try query()
            }
            defer { model.serviceQuery = nil }
            try respond(Data(line.utf8), model: model, output: output)
        } else if fds[1].revents != 0 {
            try query()
        }
    }
}

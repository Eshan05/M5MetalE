import Foundation
import MetalEngine

/// One JSON object per line. Only checked answers are emitted.
func answerDocuments() throws {
    struct Question: Decodable {
        let document: String
        let question: String
        let limit: Int?
    }
    let decoder = JSONDecoder(), encoder = JSONEncoder()
    let answerer = try DocumentAnswerer(store: OllamaModel(name: "lfm3-omni:latest"), context: MetalContext())
    while let line = readLine() {
        let request = try decoder.decode(Question.self, from: Data(line.utf8))
        let result = try answerer.answer(document: request.document, question: request.question, limit: request.limit ?? 256)
        var output = try encoder.encode(result)
        output.append(0x0a)
        try FileHandle.standardOutput.write(contentsOf: output)
    }
}

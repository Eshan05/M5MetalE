"""Instrument both disposable workers after timing. Never include input files in results."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
src = path.read_text()
if "import CryptoKit" not in src:
    src = "import CryptoKit\n" + src
for needle, replacement in [
    ("    let text: [String]", """    let inputDigests: [String]
    let audioDigest: String
    let pcmDigest: String
    let text: [String]"""),
    ("        var lengths = [Int]()", """        var audits = [String]()
        pcmHash = SHA256()
        var soundHash = SHA256()
        var lengths = [Int]()"""),
    ("    let cache: VisualCache", "    var pcmHash = SHA256()\n    let cache: VisualCache"),
    ("            input.times = movie.times", """            movie.samples.withUnsafeBytes { pcmHash.update(bufferPointer: $0) }
            input.times = movie.times"""),
    ("            lengths.append(input.ids.count)", """
            var hash = SHA256()
            input.ids.withUnsafeBytes { hash.update(bufferPointer: $0) }
            for span in input.spans {
                [span.startRow, span.rows].withUnsafeBytes { hash.update(bufferPointer: $0) }
                if input.ids[span.startRow] == 125031 {
                    span.values.withUnsafeBytes { soundHash.update(bufferPointer: $0) }
                } else {
                    span.values.withUnsafeBytes { hash.update(bufferPointer: $0) }
                }
            }
            audits.append(hash.finalize().map { String(format: "%02x", $0) }.joined())
            lengths.append(input.ids.count)"""),
    ("return BatchReply(text:", """return BatchReply(inputDigests: audits,
            audioDigest: soundHash.finalize().map { String(format: "%02x", $0) }.joined(),
            pcmDigest: pcmHash.finalize().map { String(format: "%02x", $0) }.joined(), text:""")
]:
    if src.count(needle) != 1:
        raise ValueError("Media batch layout changed")
    src = src.replace(needle, replacement)
path.write_text(src)

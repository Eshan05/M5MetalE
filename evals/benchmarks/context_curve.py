"""Measure single-request LFM3 Omni decode across eight code-review lengths."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import median

ENGINES = ("MetalEngine", "Ollama", "MLX-VLM")

# Character offsets into the same Python excerpt as the 2K and 32K release tests.
EXCERPTS = {256: 1028, 512: 1914, 1024: 3353, 2049: 6887, 4096: 15620,
            8192: 31989, 16384: 62161, 32585: 126658}


def read_curve(path):
    """Require every engine, input length and round before reporting any rates."""
    rates = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = row["engine"], int(row["input_tokens"]), int(row["round"])
            rate = float(row["decode_tps"])
            if (key in rates or int(row["output_tokens"]) != 128 or not math.isfinite(rate)
                    or rate <= 0 or len(bytes.fromhex(row["reply_sha256"])) != 32):
                raise ValueError(f"Invalid context measurement: {key}")
            rates[key] = rate
    expected = {(e, n, i) for e in ENGINES for n in EXCERPTS for i in (1, 2, 3)}
    if rates.keys() != expected:
        raise ValueError(f"Unexpected context sweep coverage: {rates.keys() ^ expected}")
    return {e: {n: median(rates[e, n, i] for i in (1, 2, 3)) for n in EXCERPTS} for e in ENGINES}


def measure(out):
    from compare import check_models, collect, worker

    check_models()
    code = next(c["promptText"] for c in collect.run.fixtures() if c["name"] == "code-review")
    out.mkdir()
    with (out / "context.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["round", "engine", "input_tokens", "output_tokens", "decode_tps", "reply_sha256"])
        lengths = list(EXCERPTS)
        for index in range(3):
            order = ENGINES[index:] + ENGINES[:index]
            # Reverse once, then rotate by half a sweep to vary the starting load.
            seq = (lengths, lengths[::-1], lengths[4:] + lengths[:4])[index]
            for engine in order:
                with worker(engine, "long", out / f"server-{index}.log", 32768) as (_, send):
                    for i, length in enumerate(seq):
                        if i:
                            # Interleave an unrelated prompt. Engines may retain older prefixes.
                            send(dict(prompt="Explain a magnetic compass.", limit=12))
                        prompt = ("Review the following code excerpt.\n" + code[184:EXCERPTS[length]] +
                                  "\nExplain the control flow, enumerate at least eight edge cases and give detailed "
                                  "regression tests. Use concrete examples and include test code.")
                        reply = send(dict(prompt=prompt, limit=128))
                        if (reply["input"], reply["count"]) != (length, 128) or not reply["text"].strip():
                            raise ValueError((engine, length, reply["input"], reply["count"]))
                        rate = reply["decodeTPS"]
                        print(index + 1, engine, length, round(rate, 2), flush=True)
                        writer.writerow([index + 1, engine, length, 128, rate,
                                         hashlib.sha256(reply["text"].encode()).hexdigest()])
                        stream.flush()
    read_curve(out / "context.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for measurements and private logs")
    measure(parser.parse_args().output)

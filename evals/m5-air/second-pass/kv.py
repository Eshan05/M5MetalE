"""Measure zero-order entropy, 32-code bit packing and independently decodable zlib pages."""
import csv
import json
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from long_prefill import archive


def ideal_bytes(x):
    counts = np.bincount(x.reshape(-1), minlength=256)
    freq = counts[counts > 0].astype(float)
    return float(-(freq * np.log2(freq / x.size)).sum() / 8)


def measure(payload):
    # Each page has 16 contiguous int8[128] vectors followed by 16 half[4] scales.
    pages = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 2176)
    values = pages[:, :2048].copy().reshape(-1, 4, 128)
    scales = pages[:, 2048:].copy().reshape(-1, 4, 4, 2)
    assert np.isfinite(scales.view('<f2')).all() and (scales.view('<f2') > 0).all()
    # Oracle histograms per head and separately for high and low scale bytes.
    code_floor = sum(ideal_bytes(values[:, h]) for h in range(4))
    scale_floor = sum(ideal_bytes(scales[:, h, :, b]) for h in range(4) for b in range(2))
    # Signed range packing estimate with one byte minimum and one byte width per group.
    blocks = values.view(np.int8).reshape(-1, 32).astype(np.int16)
    widths = np.ceil(np.log2(np.ptp(blocks, axis=1) + 1)).astype(int)
    size = (np.minimum(32, widths * 4 + 1).sum() + scales.nbytes
            + (len(blocks) + 1) // 2)  # four-bit width incl. raw sentinel
    # Compress independent runs of 16 pages (64 tokens), plus 4-byte offset per run.
    # Raw fallback and a raw/compressed flag in the high bit of the offset.
    actual = transposed = 0
    for i in range(0, len(payload), 16 * 2176):
        chunk = payload[i:i + 16 * 2176]
        packed = zlib.compress(chunk, 1)
        assert zlib.decompress(packed) == chunk
        actual += 4 + min(len(chunk), len(packed))
        # Group 64 codes for each head/channel, then scale bytes in matching order.
        raw = np.frombuffer(chunk, dtype=np.uint8).reshape(16, 2176)
        cols = raw[:, :2048].reshape(64, 512).T.tobytes()
        aux = raw[:, 2048:].reshape(64, 32).T.tobytes()
        encoded = zlib.compress(cols + aux, 1)
        decoded = np.frombuffer(zlib.decompress(encoded), dtype=np.uint8)
        keys = decoded[:32768].reshape(512, 64).T.reshape(16, 2048)
        extra = decoded[32768:].reshape(32, 64).T.reshape(16, 128)
        assert np.hstack([keys, extra]).tobytes() == chunk
        transposed += 4 + min(len(chunk), len(encoded))
    return len(payload), round(code_floor), round(scale_floor), int(size), actual, transposed


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow("prompt,full_layer,kind,raw,code_floor,scale_floor,range_est,zlib64,columns64".split(","))
for case in archive.fixtures():
    tokens = case['prefix'] + case['nextTurn']
    if len(tokens) != 32640:
        continue
    print(case['name'], file=sys.stderr)
    data = subprocess.check_output([sys.argv[1]], input=json.dumps(tokens).encode())
    n = len(tokens) * 4 * 136
    assert len(data) == 12 * n
    for j in range(12):
        writer.writerow([case['name'], j // 2, 'KV'[j % 2], *measure(data[j*n:(j+1)*n])])
    del data
    sys.stdout.flush()

"""Reference LFM3 forward using MLX 0.32.5 (the exact MLX Ollama bundles).

Mirrors ollama's mlxrunner/model/lfm3/lfm3.go. Used to validate the Swift
CPU implementation and to localize discrepancies.
"""
import json
import math
import os
import struct
import sys

import mlx.core as mx
import numpy as np

MODELS = os.path.expanduser(os.environ.get("OLLAMA_MODELS") or "~/.ollama/models")
MANIFEST = f"{MODELS}/manifests/registry.ollama.ai/library/lfm3-omni/latest"
BLOBS = f"{MODELS}/blobs"
PREFIX = "model.language_model"


def load_manifest():
    m = json.load(open(MANIFEST))
    return {l["name"]: os.path.join(BLOBS, "sha256-" + l["digest"].split(":")[1])
            for l in m["layers"] if "name" in l}


FILES = load_manifest()


def read_blob(name):
    path = FILES[name]
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = data[start:end]
        dt = info["dtype"]
        if dt == "BF16":
            arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32)
        elif dt == "U32":
            arr = np.frombuffer(raw, dtype=np.uint32)
        elif dt == "U8":
            arr = np.frombuffer(raw, dtype=np.uint8)
        else:
            raise ValueError(f"{key}: unsupported dtype {dt}")
        arr = arr.reshape(info["shape"]) if info["shape"] else arr.reshape(())
        out[key] = mx.array(arr)
    return out


_cache = {}


def tensor(name):
    base = name.split(".scale")[0].split(".global_scale")[0]
    if base not in _cache:
        _cache[base] = read_blob(base)
    return _cache[base][name]


Q_SUFFIXES = (".weight",)


def is_quantized(base):
    # A tensor is NVFP4 if its blob header has a .scale entry.
    try:
        d = tensor(base + ".scale")
        return True
    except KeyError:
        return False


def linear(x, name):
    if is_quantized(name):
        w = tensor(name)
        s = tensor(name + ".scale")
        g = tensor(name + ".global_scale")
        # MLX folds the tensor scale as global/(448*6); ModelOpt stores global
        # such that w = e2m1 * block * global, hence the 448*6 factor.
        wd = mx.dequantize(w, s, group_size=16, bits=4, mode="nvfp4",
                           global_scale=g * (448 * 6), dtype=mx.float32)
        return x @ wd.T
    return x @ tensor(name).T


def rms(x, w, eps):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * w


cfg = json.loads(open(FILES["config.json"]).read())["text_config"]
H = cfg["hidden_size"]
NH = cfg["num_attention_heads"]
NKV = cfg["num_key_value_heads"]
HD = cfg["head_dim"]
EPS = cfg["norm_eps"]
LAYER_TYPES = cfg["layer_types"]
SW = cfg["sliding_window"]
SANDWICH = cfg["use_sandwich_norm"]
ROPE = cfg["rope_parameters"]
FULL_THETA = ROPE["full_attention"]["rope_theta"]
FULL_PART = ROPE["full_attention"]["partial_rotary_factor"]
SLID_THETA = ROPE["sliding_attention"]["rope_theta"]


def rope_freqs(theta, partial):
    half = HD // 2
    rotated = int(HD * partial) // 2
    freqs = []
    for i in range(half):
        freqs.append(theta ** (2 * i / HD) if i < rotated else 1e30)
    return mx.array(freqs, dtype=mx.float32) if partial < 1 else None


FULL_FREQS = rope_freqs(FULL_THETA, FULL_PART)
SCALE = 1 / math.sqrt(HD)


_dump = None


def rec(stage, x):
    if _dump is not None:
        _dump[stage] = np.array(x.astype(mx.float32)).reshape(-1)


def conv_block(x, i):
    p = f"{PREFIX}.layers.{i}.conv"
    proj = linear(x, f"{p}.in_proj.weight")
    rec(f"{i}.conv_proj", proj)
    b, gate, xin = proj[:, :H], proj[:, H:2 * H], proj[:, 2 * H:]
    conv_in = b * xin
    rec(f"{i}.conv_in", conv_in)
    rec(f"{i}.conv_gate", gate)
    kernel = tensor(f"{p}.conv.weight").reshape(H, 7)[:, :, None]
    padded = mx.pad(conv_in[None], [(0, 0), (6, 0), (0, 0)])
    y = mx.conv1d(padded, kernel, stride=1, padding=0, groups=H)
    rec(f"{i}.conv_raw", y[0])
    rec(f"{i}.conv_gated", gate * y[0])
    return linear(gate * y[0], f"{p}.out_proj.weight")


def attention(x, i, sliding):
    p = f"{PREFIX}.layers.{i}.self_attn"
    L = x.shape[0]
    q = linear(x, f"{p}.q_proj.weight").reshape(L, NH, HD).transpose(1, 0, 2)[None]
    k = linear(x, f"{p}.k_proj.weight").reshape(L, NKV, HD).transpose(1, 0, 2)[None]
    v = linear(x, f"{p}.v_proj.weight").reshape(L, NKV, HD).transpose(1, 0, 2)[None]
    q = rms(q, tensor(f"{p}.q_norm.weight"), EPS)
    k = rms(k, tensor(f"{p}.k_norm.weight"), EPS)
    pos = 0
    if sliding:
        q = mx.fast.rope(q, HD, traditional=False, base=SLID_THETA, scale=1.0, offset=pos)
        k = mx.fast.rope(k, HD, traditional=False, base=SLID_THETA, scale=1.0, offset=pos)
    else:
        q = mx.fast.rope(q, HD, traditional=False, base=None, scale=1.0, offset=pos, freqs=FULL_FREQS)
        k = mx.fast.rope(k, HD, traditional=False, base=None, scale=1.0, offset=pos, freqs=FULL_FREQS)
    idx = mx.arange(L)
    mask = idx[None, :] <= idx[:, None]
    if sliding:
        mask = mask & (idx[None, :] >= (idx[:, None] - SW + 1))
    mask = mx.where(mask, 0.0, -1e9)[None, None]
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE, mask=mask)
    out = out.transpose(0, 2, 1, 3).reshape(L, NH * HD)
    gate = mx.sigmoid(linear(x, f"{p}.gate_proj.weight"))
    out = (out.reshape(L, NH, HD) * gate[:, :, None]).reshape(L, NH * HD)
    return linear(out, f"{p}.o_proj.weight")


def mlp(x, i):
    p = f"{PREFIX}.layers.{i}.feed_forward"
    a = linear(x, f"{p}.w1.weight")
    b = linear(x, f"{p}.w3.weight")
    return linear(mx.sigmoid(a) * a * b, f"{p}.w2.weight")


def forward(ids, dump=None):
    global _dump
    _dump = dump
    E = tensor(f"{PREFIX}.embed_tokens.weight")
    h = E[mx.array(ids)]
    for i, t in enumerate(LAYER_TYPES):
        p = f"{PREFIX}.layers.{i}"
        x = h
        n = rms(h, tensor(f"{p}.operator_norm.weight"), EPS)
        rec(f"{i}.normed", n)
        op = conv_block(n, i) if t == "conv" else attention(n, i, t == "sliding_attention")
        rec(f"{i}.op", op)
        if SANDWICH:
            op = rms(op, tensor(f"{p}.post_operator_norm.weight"), EPS)
        rec(f"{i}.op_post", op)
        h = x + op
        rec(f"{i}.h1", h)
        n2 = rms(h, tensor(f"{p}.ffn_norm.weight"), EPS)
        rec(f"{i}.ffn_in", n2)
        f = mlp(n2, i)
        rec(f"{i}.ffn", f)
        if SANDWICH:
            f = rms(f, tensor(f"{p}.post_ffn_norm.weight"), EPS)
        rec(f"{i}.ffn_post", f)
        h = h + f
        rec(f"{i}.h2", h)
    h = rms(h, tensor(f"{PREFIX}.embedding_norm.weight"), EPS)
    return h @ E.T


if __name__ == "__main__":
    ids = [int(t) for t in open(sys.argv[1]).read().split()]
    dump = {}
    logits = forward(ids, dump)[-1]
    mx.eval(logits)
    top = mx.argsort(logits)[-10:][::-1].tolist()
    vals = logits[top].tolist()
    m = max(vals)
    for t, v in zip(top, vals):
        print(t, v - m)
    if len(sys.argv) > 2:
        np.savez(sys.argv[2], **dump)
        print("dumped stages to", sys.argv[2])

"""Audio encoder + projector reference: port of Ollama lfm3audio/encoder.go.

Consumes the log-mel features written by audio_features_reference.py and
produces [tokens, 2048] language-model embeddings for the clip.
"""
import math
import sys

import numpy as np
import mlx.core as mx

sys.path.insert(0, '.')
from lfm3_reference import tensor, FILES  # noqa: E402

P = "model.audio_encoder."
E = P + "lfm."
PR = "model.audio_projector."
HIDDEN, INTER = 768, 2560
HEADS, KV, HD = 8, 4, 96
EPS = 1e-5
CONV_KERNEL = 3
WINDOW = 32
THETA = 1e6
LAYER_TYPES = ["conv", "conv", "full_attention", "conv", "conv", "full_attention",
               "conv", "conv", "full_attention", "conv", "conv", "full_attention",
               "conv", "conv", "full_attention", "full_attention", "full_attention"]


def rms(x, w):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def layer_norm(x, w, b):
    return (x - mx.mean(x, axis=-1, keepdims=True)) / mx.sqrt(
        mx.var(x, axis=-1, keepdims=True) + EPS) * w + b


def linear(x, name):
    w = tensor(name + ".weight")
    while w.ndim > 2 and w.shape[-1] == 1:
        w = mx.squeeze(w, axis=-1)
    y = x @ w.T
    if name + ".bias" in FILES:
        y = y + tensor(name + ".bias")
    return y


def silu(x):
    return x * mx.sigmoid(x)


def conv2d(x, name, groups, stride=2):
    w = mx.transpose(tensor(name + ".weight"), (0, 2, 3, 1))
    return mx.conv2d(x, w, stride=stride, padding=1, groups=groups) + tensor(name + ".bias")


def downsample(features):
    # features: [mel, frames]
    x = features
    h = x[None, :, :, None]                     # [1, mel, frames, 1]
    h = silu(conv2d(h, P + "downsample.conv_in", 1))
    h = silu(linear(conv2d(h, P + "downsample.conv_mid", 256), P + "downsample.lin_mid"))
    h = silu(linear(conv2d(h, P + "downsample.conv_end", 256), P + "downsample.lin_end"))
    tokens, ch, mels = h.shape[2], h.shape[3], h.shape[1]
    h = mx.reshape(mx.transpose(h, (0, 2, 3, 1)), (tokens, ch * mels))
    return linear(h, P + "downsample.lin_out")


def window_mask(length):
    q = mx.arange(length)[:, None]
    k = mx.arange(length)[None, :]
    blocked = mx.array(-math.inf, dtype=mx.float32)
    open_ = mx.array(0.0, dtype=mx.float32)
    too_old = k <= (q - WINDOW)
    mask = mx.where(k > q, blocked, mx.where(too_old, blocked, open_))
    return mask[None, None]


def short_conv(x, prefix):
    proj = linear(x, prefix + ".in_proj")
    b, c, inp = proj[:, :, :HIDDEN], proj[:, :, HIDDEN:2 * HIDDEN], proj[:, :, 2 * HIDDEN:]
    kernel = mx.transpose(tensor(prefix + ".conv.weight"), (0, 2, 1))   # [D, K, 1]
    padded = mx.pad(b * inp, [(0, 0), (CONV_KERNEL - 1, 0), (0, 0)])
    y = mx.conv1d(padded, kernel, stride=1, padding=0, groups=HIDDEN)
    return linear(c * y, prefix + ".out_proj")


def attention(x, prefix, mask):
    length = x.shape[1]
    q = rms(mx.reshape(linear(x, prefix + ".q_proj"), (1, length, HEADS, HD)),
            tensor(prefix + ".q_layernorm.weight"))
    k = rms(mx.reshape(linear(x, prefix + ".k_proj"), (1, length, KV, HD)),
            tensor(prefix + ".k_layernorm.weight"))
    v = mx.reshape(linear(x, prefix + ".v_proj"), (1, length, KV, HD))
    q = mx.transpose(q, (0, 2, 1, 3))
    k = mx.transpose(k, (0, 2, 1, 3))
    v = mx.transpose(v, (0, 2, 1, 3))
    q = mx.fast.rope(q, HD, traditional=False, base=THETA, scale=1.0, offset=0)
    k = mx.fast.rope(k, HD, traditional=False, base=THETA, scale=1.0, offset=0)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(HD), mask=mask)
    out = mx.reshape(mx.transpose(out, (0, 2, 1, 3)), (1, length, HEADS * HD))
    return linear(out, prefix + ".out_proj")


def mlp(x, prefix):
    a = linear(x, prefix + ".w1")
    b = linear(x, prefix + ".w3")
    return linear(silu(a) * b, prefix + ".w2")


def encode(features):
    h = downsample(features)[None]              # [1, tokens, hidden]
    mask = window_mask(h.shape[1])
    for i, kind in enumerate(LAYER_TYPES):
        p = f"{E}layers.{i}"
        normed = rms(h, tensor(p + ".operator_norm.weight"))
        op = short_conv(normed, p + ".conv") if kind == "conv" else attention(normed, p + ".self_attn", mask)
        h = h + op
        h = h + mlp(rms(h, tensor(p + ".ffn_norm.weight")), p + ".feed_forward")
    h = rms(h, tensor(E + "embedding_norm.weight"))[0]
    h = layer_norm(h, tensor(PR + "layer_norm.weight"), tensor(PR + "layer_norm.bias"))
    h = linear(h, PR + "linear_1")
    h = 0.5 * h * (1 + mx.erf(h / math.sqrt(2)))   # exact GELU in float32
    return linear(h, PR + "linear_2")


if __name__ == "__main__":
    # features are mel-major [mel * frames + frame]
    raw = np.loadtxt("evals/reference/audio_features_py.txt", dtype=np.float32)
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 249
    mel = 128
    feats = mx.array(raw.reshape(mel, frames))
    out = encode(feats)
    mx.eval(out)
    print("out", out.shape)
    np.save("evals/reference/audio_encoder_mlx.npy", np.array(out))
    print("saved evals/reference/audio_encoder_mlx.npy")

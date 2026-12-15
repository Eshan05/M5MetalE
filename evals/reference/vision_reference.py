"""Vision tower + projector reference, a direct port of Ollama's lfm3/vision.go.

Runs on MLX 0.32.5. Input is a synthetic [N, 1536] patch tensor (2 frames x
16x16 x 3 per patch) and a patch-grid height x width.
"""
import sys
import numpy as np
import mlx.core as mx

sys.path.insert(0, '.')
from lfm3_reference import tensor  # noqa: E402

P = "model.vision_tower."
CFG = dict(hidden=1024, heads=16, kv_heads=8, inter=2560, eps=1e-5,
           merge=2, kernel=3, theta=1e6)
HEIGHT, WIDTH = 8, 8
if len(sys.argv) > 2 and not sys.argv[1].endswith('.py'):
    HEIGHT, WIDTH = int(sys.argv[1]), int(sys.argv[2])
N = HEIGHT * WIDTH


def rms(x, w):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + CFG["eps"]) * w


def layer_norm(x, w, b, eps=1e-5):
    return (x - mx.mean(x, axis=-1, keepdims=True)) / mx.sqrt(
        mx.var(x, axis=-1, keepdims=True) + eps) * w + b


def linear(x, name):
    return x @ tensor(name + ".weight").T


def position_ids():
    m = CFG["merge"]
    coords = []
    for bh in range(0, HEIGHT, m):
        for bw in range(0, WIDTH, m):
            for dh in range(m):
                for dw in range(m):
                    coords.append((bh + dh, bw + dw))
    return mx.array(np.array(coords, dtype=np.float32))


def rotary_angles():
    spatial = CFG["hidden"] // CFG["heads"] // 2      # 32
    inv = mx.array(np.array(
        [CFG["theta"] ** (-2 * i / spatial) for i in range(spatial // 2)],
        dtype=np.float32))
    pos = position_ids()
    h = pos[:, 0:1]
    w = pos[:, 1:2]
    angles = mx.concatenate([h * inv, w * inv], axis=1)
    angles = mx.concatenate([angles, angles], axis=1)
    return mx.cos(angles), mx.sin(angles)


def rotate(x, cos, sin):
    left = x[:, :, : x.shape[2] // 2]
    right = x[:, :, x.shape[2] // 2:]
    rotated = mx.concatenate([-right, left], axis=2)
    cos = cos[:, None]
    sin = sin[:, None]
    return x * cos + rotated * sin


def conv_forward(x, i):
    prefix = f"{P}layers.{i}.conv"
    d = CFG["hidden"]
    proj = linear(x, prefix + ".in_proj")
    gate_in = proj[:, :d]
    gate_out = proj[:, d:2 * d]
    content = proj[:, 2 * d:]
    m = CFG["merge"]
    image = mx.reshape(gate_in * content, (HEIGHT // m, WIDTH // m, m, m, d))
    image = mx.reshape(image.transpose(0, 2, 1, 3, 4), (1, HEIGHT, WIDTH, d))
    pad = CFG["kernel"] // 2
    w = mx.transpose(tensor(prefix + ".spatial_conv.weight"), (0, 2, 3, 1))
    image = mx.conv2d(image, w, stride=1, padding=pad, groups=d)
    image = mx.reshape(image, (HEIGHT // m, m, WIDTH // m, m, d))
    image = mx.reshape(image.transpose(0, 2, 1, 3, 4), (N, d))
    return linear(gate_out * image, prefix + ".out_proj")


def attention_forward(x, i, cos, sin):
    prefix = f"{P}layers.{i}.self_attn"
    width = CFG["hidden"] // CFG["heads"]
    q = rms(mx.reshape(linear(x, prefix + ".q_proj"), (N, CFG["heads"], width)),
            tensor(prefix + ".q_layernorm.weight"))
    k = rms(mx.reshape(linear(x, prefix + ".k_proj"), (N, CFG["kv_heads"], width)),
            tensor(prefix + ".k_layernorm.weight"))
    v = mx.reshape(linear(x, prefix + ".v_proj"), (N, CFG["kv_heads"], width))
    q = rotate(q, cos, sin)[None].transpose(0, 2, 1, 3)
    k = rotate(k, cos, sin)[None].transpose(0, 2, 1, 3)
    v = v[None].transpose(0, 2, 1, 3)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / np.sqrt(width))
    out = mx.reshape(out.transpose(0, 2, 1, 3), (N, CFG["hidden"]))
    return linear(out, prefix + ".out_proj")


def mlp(x, i):
    prefix = f"{P}layers.{i}.feed_forward"
    a = linear(x, prefix + ".w1")
    b = linear(x, prefix + ".w3")
    return linear(mx.sigmoid(a) * a * b, prefix + ".w2")


def forward(pixels):
    x = linear(pixels, P + "patchifier")
    x = rms(x, tensor(P + "embedding_norm.weight"))
    cos, sin = rotary_angles()
    layer_types = ["conv", "conv", "full_attention", "conv", "full_attention", "conv",
                   "full_attention", "conv", "full_attention", "conv", "full_attention",
                   "conv", "full_attention", "conv"]
    for i, kind in enumerate(layer_types):
        normalized = rms(x, tensor(f"{P}layers.{i}.operator_norm.weight"))
        op = conv_forward(normalized, i) if kind == "conv" else attention_forward(normalized, i, cos, sin)
        h = x + op
        x = h + mlp(rms(h, tensor(f"{P}layers.{i}.ffn_norm.weight")), i)
    # The projector receives the final residual directly. Embedding RMSNorm belongs only after patchification.
    # projector
    m = "model.multi_modal_projector."
    x = layer_norm(x, tensor(m + "layer_norm.weight"), tensor(m + "layer_norm.bias"))
    x = mx.reshape(x, (N // 4, 4096))
    x = linear(x, m + "linear_1")
    x = x * 0.5 * (1 + mx.erf(x / np.sqrt(2)))       # GELU
    x = linear(x, m + "linear_2")
    return x


if __name__ == "__main__":
    if len(sys.argv) > 3:
        pixels = np.fromfile(sys.argv[3], dtype=np.float32).reshape(N, 1536)
        out_name = sys.argv[4] if len(sys.argv) > 4 else "evals/reference/vision_mlx.npy"
    else:
        rng = np.random.default_rng(0)
        pixels = rng.standard_normal((N, 1536)).astype(np.float32)
        pixels.tofile("evals/reference/vision_pixels.bin")
        out_name = "evals/reference/vision_mlx.npy"
    out = forward(mx.array(pixels))
    mx.eval(out)
    print("out", out.shape)
    np.save(out_name, np.array(out))
    print("saved", out_name)

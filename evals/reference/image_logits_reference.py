"""Decoder parity for the image path.

Uses the MLX vision reference output for the 100x61 test image, splices it
into the decoder input exactly where the engine does (rows 1..78), and
prints the resulting top-5 logits.
"""
import sys
import numpy as np
import mlx.core as mx

sys.path.insert(0, '.')
import lfm3_reference as R

ids = [125009] + [125030] * 77 + [125010] + [int(t) for t in open('evals/reference/image_prompt_text.ids').read().split()]
features = mx.array(np.load('evals/reference/vision_mlx_1422.npy'))

E = R.tensor(f"{R.PREFIX}.embed_tokens.weight")
h = E[mx.array(ids)]
h = mx.concatenate([h[:1], features.astype(h.dtype), h[78:]], axis=0)

# Same layer loop as lfm3_reference.forward, starting from h.
for i, t in enumerate(R.LAYER_TYPES):
    p = f"{R.PREFIX}.layers.{i}"
    x = h
    n = R.rms(h, R.tensor(f"{p}.operator_norm.weight"), R.EPS)
    op = R.conv_block(n, i) if t == "conv" else R.attention(n, i, t == "sliding_attention")
    if R.SANDWICH:
        op = R.rms(op, R.tensor(f"{p}.post_operator_norm.weight"), R.EPS)
    h = x + op
    f = R.mlp(R.rms(h, R.tensor(f"{p}.ffn_norm.weight"), R.EPS), i)
    if R.SANDWICH:
        f = R.rms(f, R.tensor(f"{p}.post_ffn_norm.weight"), R.EPS)
    h = h + f
h = R.rms(h, R.tensor(f"{R.PREFIX}.embedding_norm.weight"), R.EPS)
logits = h @ E.T
logits = logits[-1]
mx.eval(logits)
top = mx.argsort(logits)[-5:][::-1].tolist()
vals = logits[top].tolist()
m = max(vals)
print("reference top-5:", [(t, round(v - m, 3)) for t, v in zip(top, vals)])

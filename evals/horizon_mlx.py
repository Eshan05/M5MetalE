"""Greedy MLX-VLM conversation adapter, retaining only exact token prefixes."""
import copy
import time

import mlx.core as mx
import mlx.nn as nn
import mlx_vlm
from mlx_vlm.generate.ar import generate_step
from mlx_vlm.models.cache import KVCache, QuantizedKVCache


class Head(nn.Module):
    """Optional benchmark profile, using the same scale as benchmarks/vlm.py."""
    def __init__(self, weights):
        super().__init__()
        self.factor = mx.max(mx.abs(weights)).astype(mx.float32) / (448 * 6)
        self.weight, self.scales = mx.quantize(weights.astype(mx.float32) / self.factor,
                                               bits=4, group_size=16, mode="nvfp4")
        self.calls = 0
        mx.eval(self.parameters())

    def __call__(self, x):
        self.calls += 1
        return mx.quantized_matmul(x, self.weight, scales=self.scales, transpose=True,
                                   bits=4, group_size=16, mode="nvfp4") * self.factor.astype(x.dtype)


def load(directory, q8):
    model, processor = mlx_vlm.load(str(directory))
    lm = model.language_model
    if q8:
        lm.config = copy.copy(lm.config)
        lm.config.tie_word_embeddings = False
        lm.lm_head = Head(lm.model.embed_tokens.weight)

    def conversation():
        prefix, cache = [], None

        def answer(text, ids, limit):
            nonlocal prefix, cache
            if not prefix or len(prefix) >= len(ids) or ids[:len(prefix)] != prefix:
                prefix = []
                cache = [QuantizedKVCache(group_size=32, bits=8) if q8 and type(c) is KVCache else c
                         for c in lm.make_cache()]
            reused = len(prefix)
            before = lm.lm_head.calls if q8 else None
            start = time.monotonic()
            step = generate_step(mx.array([ids[reused:]]), model, None, None, max_tokens=limit,
                                 temperature=0.0, prompt_cache=cache,
                                 logit_bias={i: -1e9 for i in (124899, 125012, 125015, 125032)})
            emitted, first, reason = [], None, "length"
            try:
                for token, _ in step:
                    emitted.append(token)
                    if token in (124900, 125014, 124895):
                        reason = "stop"
                        break
                    if first is None and processor.tokenizer.decode([token]).strip():
                        first = time.monotonic() - start
            finally:
                step.close()
            mx.synchronize()
            # generate_step runs one step ahead, including the stop token.
            prefix = ids + emitted
            global_kv = [c for c in cache if type(c) is (QuantizedKVCache if q8 else KVCache)]
            offsets = [c.offset for c in global_kv]
            if len(offsets) != 6 or set(offsets) != {len(prefix)}:
                raise RuntimeError(f"Unexpected MLX cache offsets {offsets} vs {len(prefix)}")
            if q8 and (lm.lm_head.calls <= before or any(c.bits != 8 or c.group_size != 32
                                                         for c in global_kv)):
                raise RuntimeError("Quantized profile bypassed")
            visible = emitted[:-1] if reason == "stop" else emitted
            return dict(answer=processor.tokenizer.decode(visible, skip_special_tokens=False),
                        cached_tokens=reused, reason=reason, generated=len(emitted),
                        first_s=first, total_s=time.monotonic() - start)

        return answer

    return conversation

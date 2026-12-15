"""One offline MLX-VLM worker. Match the media worker's one-row timing protocol."""
import json
import sys
import cv2
import time
import wave

import mlx.core as mx
import mlx_vlm
import numpy as np
from mlx_vlm.generate.ar import generate_step
from PIL import Image

model, processor = mlx_vlm.load(sys.argv[1])


q8 = sys.argv[2:] == ["--q8"]
if q8:
    import copy
    import mlx.nn as nn
    from mlx_vlm.models.cache import KVCache, QuantizedKVCache

    class NVFP4Head(nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.factor = mx.max(mx.abs(weight)).astype(mx.float32) / (448 * 6)
            self.weight, self.scales = mx.quantize(
                weight.astype(mx.float32) / self.factor, bits=4, group_size=16, mode="nvfp4")
            self.calls = 0
            mx.eval(self.parameters())

        def __call__(self, x):
            self.calls += 1
            return mx.quantized_matmul(x, self.weight, scales=self.scales, transpose=True,
                                       bits=4, group_size=16, mode="nvfp4") * self.factor.astype(x.dtype)

    lm = model.language_model
    lm.config = copy.copy(lm.config)
    lm.config.tie_word_embeddings = False
    lm.lm_head = NVFP4Head(lm.model.embed_tokens.weight)


def generate(case):
    options = {}
    if q8:
        calls = lm.lm_head.calls
        # Preserve the rotating sliding-window caches.
        cache = [QuantizedKVCache(group_size=32, bits=8) if type(c) is KVCache else c
                 for c in lm.make_cache()]
        options["prompt_cache"] = cache
    start = time.perf_counter()

    def elapsed():
        return (time.perf_counter() - start) * 1000

    prompt = "<|startoftext|><|im_start|>user\n"
    audio = images = None
    video = {}
    if case.get("video"):
        capture = cv2.VideoCapture(case["video"])
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
        count = min(len(frames), max(4, int(min(384, len(frames) * 2 / fps))))
        indices = np.linspace(0, len(frames) - 1, count).round().astype(int).tolist()
        video = dict(videos=[np.stack([frames[i] for i in indices])],
                     video_metadata=[dict(fps=fps, frames_indices=indices)])
        prompt += "<|video|>"
    if case.get("wave"):
        with wave.open(case["wave"], "rb") as f:
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
                raise ValueError("Expected 16 kHz mono PCM16")
            audio = [np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("float32") / 32768]
        prompt += "<|audio|>"
    if case.get("image"):
        with Image.open(case["image"]) as image:
            images = [image.convert("RGB")]
        prompt += "<|image|>"
    prompt += case["prompt"] + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    if "rawIDs" in case:
        ids, inputs = mx.array([case["rawIDs"]]), {}
    else:
        inputs = dict(processor(text=prompt, images=images, audio=audio, **video, return_tensors="mlx"))
        ids = inputs.pop("input_ids")
    generated, times = [], []
    step = generate_step(ids, model, inputs.pop("pixel_values", None), inputs.pop("attention_mask", None),
                         max_tokens=case["limit"], temperature=0.0,
                         logit_bias={i: -1e9 for i in (124899, 125012, 125015, 125032)}, **options, **inputs)
    for token, _ in step:
        if token in (124900, 125014):
            break
        generated.append(token)
        times.append(elapsed())
    step.close()
    mx.synchronize()
    end = elapsed()
    if q8:
        global_kv = [c for c in cache if isinstance(c, QuantizedKVCache)]
        if (lm.lm_head.calls <= calls or lm.model.embed_tokens.weight.dtype != mx.bfloat16
                or len(global_kv) != 6 or not all(
                    c.bits == 8 and c.group_size == 32 and c.offset >= ids.shape[1]
                    and c.keys[0].dtype == c.values[0].dtype == mx.uint32 for c in global_kv)):
            raise ValueError("Expected NVFP4 output, BF16 embeddings and six populated 8-bit caches")
    return dict(text=[processor.tokenizer.decode(generated, skip_special_tokens=False)],
                inputLengths=[ids.shape[-1]], generated=[generated], tokenTimesMS=[times],
                firstTokenMS=[times[0] if times else None], completedMS=[end])


def speech(text, seed):
    mx.random.seed(seed)
    start = time.perf_counter()
    def encode(s):
        return processor.tokenizer.encode(s, add_special_tokens=False)
    ids = [124894, 124899] + encode("system\nRead this with a female voice in American English.")
    ids += [124900, 207, 124899] + encode("user\n") + encode(text)
    ids += [124900, 207, 124899, 63514, 207, 124901, 124902, 125012]
    result = model.generate_audio(mx.array([ids]), processor.tokenizer, generation_mode="audio",
                                  max_tokens=25 + 10 * len(encode(text)))
    mx.eval(result.audio)
    elapsed = time.perf_counter() - start
    pcm = np.asarray(result.audio, dtype=np.float32)
    if result.sample_rate != 24000 or not np.isfinite(pcm).all() or not np.any(pcm):
        raise ValueError("Invalid speech waveform")
    return dict(duration=pcm.size / result.sample_rate, total=elapsed, reason=result.finish_reason)


def burst(tasks):
    from mlx_vlm.generate.ar import batch_generate
    prompts = [t["prompt"] for t in tasks]
    result = batch_generate(model, processor, prompts=prompts, max_tokens=[t["limit"] for t in tasks],
                            verbose=False)
    return dict(text=result.texts, count=result.stats.generation_tokens, inputs=result.stats.prompt_tokens)


for line in sys.stdin:
    request = json.loads(line)
    if isinstance(request, list):
        case, = request
        result = generate(case)
    elif "speech" in request:
        result = speech(request["speech"], request["seed"])
    else:
        result = burst(request["burst"])
    print(json.dumps(result), flush=True)

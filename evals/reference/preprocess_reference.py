"""Image preprocessing reference: direct port of Ollama lfm3/media.go.

Input: raw RGB image (uint8, H x W x 3). Output: patch tensor [N, 1536]
and grid geometry. Saves the test image and expected patches for the Swift
cross-check.
"""
import math
import numpy as np

PATCH = 16
MERGE = 2
TEMPORAL = 2
MIN_PIXELS = 65536
MAX_PIXELS = 2097152


def resize_grid(height, width, factor, min_pixels, max_pixels):
    f = float(factor)
    h = round(height / f) * f          # Go RoundToEven, but these are .0 values
    w = round(width / f) * f
    area = h * w
    if area > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(f, math.floor(height / scale / f) * f)
        w = max(f, math.floor(width / scale / f) * f)
    elif area < min_pixels:
        scale = math.sqrt(min_pixels / height / width)
        h = math.ceil(height * scale / f) * f
        w = math.ceil(width * scale / f) * f
    return int(h), int(w)


def cubic_weight(x):
    x = abs(x)
    if x < 1:
        return (1.5 * x - 2.5) * x * x + 1
    if x < 2:
        return ((-0.5 * x + 2.5) * x - 4) * x + 2
    return 0.0


def bicubic_plan(source, target):
    plan = []
    scale = source / target
    filter_scale = max(scale, 1)
    for output in range(target):
        center = (output + 0.5) * scale
        first = max(0, int(math.floor(center - 2 * filter_scale - 0.5)))
        last = min(source, int(math.ceil(center + 2 * filter_scale - 0.5)) + 1)
        taps, total = [], 0.0
        for inp in range(first, last):
            weight = cubic_weight((inp + 0.5 - center) / filter_scale)
            if weight == 0:
                continue
            taps.append([inp, weight])
            total += weight
        for tap in taps:
            tap[1] /= total
        plan.append(taps)
    return plan


def rounded_byte(v):
    return np.uint8(max(0, min(255, int(math.floor(v + 0.5)))))


def resize_bicubic(img, width, height):
    sh, sw, _ = img.shape
    horizontal = np.zeros((sh, width, 3), dtype=np.uint8)
    for x, taps in enumerate(bicubic_plan(sw, width)):
        for y in range(sh):
            for ch in range(3):
                val = sum(float(img[y, i, ch]) * wt for i, wt in taps)
                horizontal[y, x, ch] = rounded_byte(val)
    output = np.zeros((height, width, 3), dtype=np.uint8)
    for y, taps in enumerate(bicubic_plan(sh, height)):
        for x in range(width):
            for ch in range(3):
                val = sum(float(horizontal[i, x, ch]) * wt for i, wt in taps)
                output[y, x, ch] = rounded_byte(val)
    return output


def preprocess(img):
    h, w, _ = img.shape
    height, width = resize_grid(h, w, PATCH * MERGE, MIN_PIXELS, MAX_PIXELS)
    resized = resize_bicubic(img, width, height)
    grid_h, grid_w = height // PATCH, width // PATCH
    channels = 3 * TEMPORAL * PATCH * PATCH
    pixels = np.zeros((grid_h * grid_w, channels), dtype=np.float32)
    row = 0
    for block_h in range(0, grid_h, MERGE):
        for block_w in range(0, grid_w, MERGE):
            for inner_h in range(MERGE):
                for inner_w in range(MERGE):
                    ph, pw = block_h + inner_h, block_w + inner_w
                    for ch in range(3):
                        for ti in range(TEMPORAL):
                            for y in range(PATCH):
                                for x in range(PATCH):
                                    px = resized[ph * PATCH + y, pw * PATCH + x, ch]
                                    idx = (((ch * TEMPORAL + ti) * PATCH + y) * PATCH + x)
                                    pixels[row, idx] = float(px) / 127.5 - 1
                    row += 1
    return pixels, grid_h, grid_w


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    h, w = 61, 100
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([
        (xx * 255 / (w - 1)), (yy * 255 / (h - 1)), ((xx + yy) % 256)
    ], axis=-1).astype(np.uint8)
    img = (img.astype(np.int32) + rng.integers(-8, 9, img.shape)).clip(0, 255).astype(np.uint8)
    img.tofile("evals/reference/image_test_rgb.bin")
    pixels, gh, gw = preprocess(img)
    pixels.astype(np.float32).tofile("evals/reference/image_test_patches.bin")
    open("evals/reference/image_test_geom.txt", "w").write(f"{gh} {gw}\n")
    print("grid", gh, gw, "patches", pixels.shape)

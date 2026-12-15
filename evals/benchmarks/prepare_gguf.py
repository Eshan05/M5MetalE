"""Pack the benchmark's pinned Ollama tensors into llama.cpp text and input GGUF files."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np

from artifacts import digest
from compare import collect

HEADER = "2f331b2b55babf81a54c9400f7d0904dcaf5369d414a470a4d6859a77b7e7202"
GGUF = "faee30fb688d077a32074f948b0ff24df3711d5225d14480522a7a87a73a7729"
MEDIA_HEADER = "1ca85e2cf7d827d10ad3ce6715f040b32592a0fe7a64ab1ca0f60d59c6b8094d"
PROJECTOR = "1800c20a0679321507db95b2d0d5e4a9f8451067b1db6c8ac392c39e60326948"
NAMES = {
    "attn_norm": "operator_norm", "post_attention_norm": "post_operator_norm",
    "post_ffw_norm": "post_ffn_norm", "ffn_norm": "ffn_norm",
    "ffn_down": "feed_forward.w2", "ffn_gate": "feed_forward.w1", "ffn_up": "feed_forward.w3",
    "attn_gate": "self_attn.gate_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_q": "self_attn.q_proj", "attn_output": "self_attn.o_proj",
    "attn_k_norm": "self_attn.k_norm", "attn_q_norm": "self_attn.q_norm",
    "shortconv.conv": "conv.conv", "shortconv.in_proj": "conv.in_proj", "shortconv.out_proj": "conv.out_proj",
}


def source(name):
    if name == "token_embd.weight":
        return "embed_tokens.weight"
    if name == "output_norm.weight":
        return "embedding_norm.weight"
    _, index, rest = name.split(".", 2)
    return f"layers.{index}.{NAMES[rest.removesuffix('.weight')]}.weight"


def media_source(name):
    if name.startswith("v.patch_embd"):
        return "vision_tower.patchifier.weight"
    if ".blk." in name:
        side, _, i, layer, suffix = name.split(".")
        tower = {"a": "audio_encoder.lfm", "v": "vision_tower"}[side]
        names = {**NAMES, "ln1": "operator_norm", "ln2": "ffn_norm",
                 "attn_q_norm": "self_attn.q_layernorm", "attn_k_norm": "self_attn.k_layernorm",
                 "attn_out": "self_attn.out_proj", "conv_dw": "conv.conv", "conv_pw1": "conv.in_proj",
                 "conv_pw2": "conv.out_proj", "conv2d_in_proj": "conv.in_proj",
                 "conv2d_out_proj": "conv.out_proj", "conv2d_spatial": "conv.spatial_conv"}
        return f"{tower}.layers.{i}.{names[layer]}.{suffix}"
    part, suffix = name.rsplit(".", 1)
    if part.startswith("a.conv1d."):
        layer = {0: "conv_in", 2: "conv_mid", 3: "lin_mid", 5: "conv_end", 6: "lin_end"}[int(part.split(".")[-1])]
        return f"audio_encoder.downsample.{layer}.{suffix}"
    names = {"a.post_ln": "audio_encoder.lfm.embedding_norm", "v.embedding_norm": "vision_tower.embedding_norm",
             "a.pre_encode.out": "audio_encoder.downsample.lin_out", "mm.input_norm": "multi_modal_projector.layer_norm",
             "mm.0": "multi_modal_projector.linear_1", "mm.2": "multi_modal_projector.linear_2",
             "mm.a.mlp.0": "audio_projector.layer_norm", "mm.a.mlp.1": "audio_projector.linear_1",
             "mm.a.mlp.3": "audio_projector.linear_2"}
    return names[part] + "." + suffix


def tensors(root, sources, name, kind, media):
    if name == "rope_freqs.weight":
        # LFM3 rotates half of each head. Leave the remaining frequencies inactive.
        yield name, 0, struct.pack("<64f", *([1.0]*32 + [1e30]*32))
        return
    key = "model." + media_source(name) if media else "model.language_model." + source(name)
    sha = sources[key]
    path = root / "blobs" / sha.replace(":", "-")
    if "sha256:" + digest(path) != sha:
        raise ValueError(key)
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        data = memoryview(f.read())

    def raw(suffix=""):
        return data[slice(*header[key + suffix]["data_offsets"])]

    if header[key]["dtype"] == "BF16":
        # Retain tied BF16 embeddings and widen the small F32 tensors exactly.
        if kind == 30:
            yield name, kind, raw()
            return
        array = (np.frombuffer(raw(), "<u2").astype("<u4") << 16).view("<f4")
        if kind == 1:
            # llama.cpp splits the temporal patchifier into two FP16 convolutions.
            frame = int(name.endswith(".1"))
            array = array.reshape(1024, 3, 2, 16, 16)[:, :, frame].astype("<f2")
        yield name, kind, array.tobytes()
        return
    # Ollama pairs adjacent nibbles. GGML pairs positions i and i+8 in each
    # group of 16, with four E4M3 scales before every 64 values.
    packed = np.frombuffer(raw(), np.uint8).reshape(-1, 8)
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(-1, 16)
    values = (codes[:, :8] | (codes[:, 8:] << 4)).reshape(-1, 32)
    scales = np.frombuffer(raw(".scale"), np.uint8).reshape(-1, 4)
    blocks = np.concatenate((scales, values), axis=1)
    # Decode the emitted GGML blocks back to the original Ollama byte order.
    pairs = blocks[:, 4:].reshape(-1, 8)
    unpacked = np.concatenate((pairs & 15, pairs >> 4), axis=1)
    restored = unpacked[:, ::2] | (unpacked[:, 1::2] << 4)
    if restored.tobytes() != raw() or blocks[:, :4].tobytes() != raw(".scale"):
        raise ValueError(f"NVFP4 round-trip failed for {name}")
    yield name, 40, blocks.tobytes()
    yield name.removesuffix(".weight") + ".scale", 0, raw(".global_scale")


def convert(template, output):
    sha = digest(template)
    if sha not in (HEADER, MEDIA_HEADER):
        raise ValueError("Expected a pinned LiquidAI GGUF header")
    media = sha == MEDIA_HEADER
    root = collect.run.checkpoint_tokenizer_path().parents[1]
    manifest = json.loads((root / "manifests/registry.ollama.ai/library/lfm3-omni/latest").read_bytes())
    sources = {t["name"]: t["digest"] for t in manifest["layers"] if "name" in t}
    # Only reuse tokenizer, architecture metadata and tensor descriptions.
    # general.file_type is the final metadata entry in this hash-pinned template.
    raw = template.read_bytes()
    src = BytesIO(raw)
    key = b"general.file_type"
    metadata = bytearray(src.read(raw.index(key) + len(key) + 8))
    count, = struct.unpack_from("<Q", metadata, 8)
    if media:
        # Omit the audio synthesis section (12 keys) for text responses.
        start = metadata.index(b"clip.has_gen_audio_encoder") - 8
        end = metadata.index(b"clip.vision.projector_type") - 8
        del metadata[start:end]
        struct.pack_into("<Q", metadata, 16, struct.unpack_from("<Q", metadata, 16)[0] - 12)
    else:
        struct.pack_into("<I", metadata, len(metadata)-4, 39)  # MOSTLY_NVFP4
    descriptors = bytearray()
    with output.open("xb") as out:
        directory_size = len(metadata)
        layouts = []
        for _ in range(count):
            name = src.read(int.from_bytes(src.read(8), "little")).decode()
            rank, = struct.unpack("<I", src.read(4))
            shape = struct.pack("<I", rank) + src.read(rank*8)
            kind, _ = struct.unpack("<IQ", src.read(12))
            if name.startswith("a.gen."):
                continue
            layouts.append((name, shape, kind))
            directory_size += len(name) + len(shape) + struct.calcsize("<QIQ")
            # Each quantized matrix gains a scalar scale descriptor.
            if not media and kind == 30 and name != "token_embd.weight":
                scale_name = name.removesuffix(".weight") + ".scale"
                directory_size += len(scale_name) + struct.calcsize("<QIQIQ")
        start = (directory_size + 31) // 32 * 32
        out.seek(start)
        total = 0
        quantized = 0
        for name, shape, kind in layouts:
            for key, dtype, data in tensors(root, sources, name, kind, media):
                dims = shape if name == key else struct.pack("<IQ", 1, 1)
                descriptors += struct.pack("<Q", len(key)) + key.encode() + dims
                descriptors += struct.pack("<IQ", dtype, out.tell()-start)
                out.write(data)
                out.write(bytes(-out.tell() % 32))
                total += 1
                quantized += dtype == 40
        if not media and quantized != 153:
            raise ValueError("Expected 153 NVFP4 matrices")
        struct.pack_into("<Q", metadata, 8, total)
        if len(metadata) + len(descriptors) > start:
            raise ValueError("GGUF directory exceeds reserved space")
        out.seek(0)
        out.write(metadata + descriptors)
    if digest(output) != (PROJECTOR if media else GGUF):
        raise ValueError("Repacked checkpoint differs from the measured GGUF")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.template, args.output)

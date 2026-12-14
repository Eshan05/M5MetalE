"""Adapt local LFM3 Omni weights to the benchmark's MLX-VLM layout on APFS."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from compare import collect, MODEL, check_models


def tensor_name(key):
    key = key.removeprefix("codec.")
    if key.endswith(".weight.scale"):
        return key.removesuffix(".weight.scale") + ".scales"
    if key.endswith(".weight.global_scale"):
        return key.removesuffix(".weight.global_scale") + ".weight_scale_2"
    return key


def convert(root, layer, index, out):
    name = layer["name"]
    src = root / "blobs" / layer["digest"].replace(":", "-")
    if name.endswith(".json"):
        if name != "audio_tokenizer/config.json" and Path(name).name != name:
            raise ValueError(name)
        if name == "config.json":
            config = json.loads(src.read_bytes())
            del config["quantization_config"]
            config["quantization"] = dict(mode="nvfp4", group_size=16, bits=4)
            (out / name).write_text(json.dumps(config, indent=2))
        else:
            (out / name).write_bytes(src.read_bytes())
        return

    directory = out / "audio_tokenizer" if name.startswith("codec.") else out
    dest = directory / f"model-{index:04d}.safetensors"
    subprocess.run(["/bin/cp", "-c", src, dest], check=True)
    # Preserve all tensor offsets and bytes. Only rewrite the padded header of the clone.
    with dest.open("r+b") as stream:
        length = int.from_bytes(stream.read(8), "little")
        old = json.loads(stream.read(length))
        new = {tensor_name(k): v for k, v in old.items() if k != "__metadata__"}
        if new != old:
            header = json.dumps(new, separators=(",", ":")).encode()
            if len(header) > length or len(new) != len(old) - int("__metadata__" in old):
                raise ValueError(f"Incompatible tensor header in {name}")
            stream.seek(8)
            stream.write(header.ljust(length))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path, help="Pinned upstream chat_template.jinja")
    args = parser.parse_args()
    if MODEL.exists():
        parser.error(f"Refusing to overwrite {MODEL}")
    root = collect.run.checkpoint_tokenizer_path().parents[1]
    manifest = json.loads((root / "manifests/registry.ollama.ai/library/lfm3-omni/latest").read_bytes())
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as tmp:
        out = Path(tmp) / MODEL.name
        (out / "audio_tokenizer").mkdir(parents=True)
        (out / "chat_template.jinja").write_bytes(args.template.read_bytes())
        for i, layer in enumerate(manifest["layers"]):
            if "name" in layer:
                convert(root, layer, i, out)
        print(check_models(out))
        out.rename(MODEL)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Casts a diffusers FLUX.2 transformer folder to a weight-only FP8 folder
(2-D weights float8_e4m3fn, config.json copied), loadable in place of
the repo's transformer (diffusion.Flux2LoadOptions.Components, light image
-transformer <out>).

    .venv/bin/python scripts/verify/make_flux2_fp8_real.py black-forest-labs/FLUX.2-klein-4B \\
        ~/.cache/light/models/checkpoints/flux2-klein-4b-fp8

The source is a Hub pipeline repo (only its transformer/ is downloaded, or
read from the cache), a local pipeline folder or a transformer folder.
Written in shards of <= 4 GB with a diffusion_pytorch_model.safetensors.index.json,
each as it fills, so host memory stays at about one shard (klein-9B: 18 GB
of BF16 in, 9.1 GB of FP8 out, on a machine with ~15 GB free).
"""
import glob, json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARD = 4 << 30


def source_dir(src):
    if os.path.isdir(src):
        tr = os.path.join(src, "transformer")
        return tr if os.path.isdir(tr) else src
    from huggingface_hub import snapshot_download
    return os.path.join(snapshot_download(src, allow_patterns=["transformer/*"]), "transformer")


def convert(src, out):
    d = source_dir(src)
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(os.path.join(out, "*.safetensors")):
        os.remove(old)  # a previous conversion's shards
    shutil.copy(os.path.join(d, "config.json"), os.path.join(out, "config.json"))
    weight_map, shard, size, names, n8, total = {}, {}, 0, [], 0, 0

    def flush():
        nonlocal shard, size
        if shard:
            name = f"diffusion_pytorch_model-{len(names) + 1:05d}.safetensors"
            save_file(shard, os.path.join(out, name), metadata={"format": "pt", "light": "fp8 weight-only cast of " + src})
            for k in shard:
                weight_map[k] = name
            names.append(name)
            shard, size = {}, 0

    for path in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(path, "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                total += t.numel()
                if t.dim() == 2 and k.endswith(".weight"):
                    t = t.to(torch.float8_e4m3fn)
                    n8 += t.numel()
                t = t.contiguous()
                nb = t.numel() * t.element_size()
                if size and size + nb > SHARD:
                    flush()
                shard[k] = t
                size += nb
    flush()
    tot = sum(os.path.getsize(os.path.join(out, n)) for n in names)
    with open(os.path.join(out, "diffusion_pytorch_model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": tot}, "weight_map": weight_map}, f, indent=2)
    print("wrote", out, f"{n8 / 1e9:.2f}B of {total / 1e9:.2f}B params in fp8,", f"{tot / 2**30:.2f} GiB in {len(names)} shard(s)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(sys.argv[1], os.path.expanduser(sys.argv[2]))

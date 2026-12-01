#!/usr/bin/env python3
"""Casts a FLUX.2, Z-Image or FLUX 3 pipeline's text encoder (klein:
Qwen3-4B / Qwen3-8B; dev: Mistral-Small-3; Z-Image: Qwen3-4B; FLUX 3 Image
Klein: Qwen3-VL-4B, whose vision tower is kept as stored) to a weight-only
FP8 folder: every 2-D linear weight of the language model float8_e4m3fn with a per-tensor F32 `<name>.weight_scale` (W ~= codes *
scale, amax mapped to 448); the embedding, norms and biases as stored; the
JSON files (config, generation config, tokenizer files if any) copied.
Shards of <= 4 GB with a model.safetensors.index.json, written as they
fill, so host memory stays at about one shard. Loadable in place of the
repo's text encoder with `light image -text-encoder <out>` or
diffusion.Flux2LoadOptions{Storage16: true, Components: {"text_encoder": out}}
(the linears stay 8-bit, widened inside each matmul).

    python scripts/verify/make_flux2_encoder_fp8_real.py black-forest-labs/FLUX.2-klein-4B \\
        ~/.cache/light/models/checkpoints/flux2-klein-4b-encoder-fp8
    python scripts/verify/make_flux2_encoder_fp8_real.py Tongyi-MAI/Z-Image-Turbo \\
        ~/.cache/light/models/checkpoints/zimage-turbo-encoder-fp8
    python scripts/verify/make_flux2_encoder_fp8_real.py black-forest-labs/flux-3-image-klein \\
        ~/.cache/light/models/checkpoints/flux3-klein-encoder-fp8

The source is a Hub pipeline repo (its text_encoder/ is downloaded or read
from the cache), a local pipeline folder or a text_encoder folder. Prints
the relative RMS weight error of per-tensor scaling and, for comparison,
per-output-channel scaling (not written; the loaders take per-tensor).
"""
import glob, json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = 448.0
SHARD = 4 << 30


def source_dir(src):
    if os.path.isdir(src):
        te = os.path.join(src, "text_encoder")
        return te if os.path.isdir(te) else src
    from huggingface_hub import snapshot_download
    return os.path.join(snapshot_download(src, allow_patterns=["text_encoder/*"]), "text_encoder")


def is_linear(k, t):
    # the vision tower of a VLM encoder (Qwen3-VL: model.visual.*) is not
    # run for text and keeps its weights as stored
    return (t.dim() == 2 and k.endswith(".weight") and t.is_floating_point() and "embed_tokens" not in k
            and "visual." not in k and "vision_tower." not in k and "multi_modal_projector." not in k)


def convert(src, out):
    d = source_dir(src)
    os.makedirs(out, exist_ok=True)
    for j in glob.glob(os.path.join(d, "*.json")) + glob.glob(os.path.join(d, "*.jinja")) + glob.glob(os.path.join(d, "*.model")):
        if not j.endswith(".index.json"):
            shutil.copy(j, os.path.join(out, os.path.basename(j)))
    err = {"per-tensor": [0.0, 0.0], "per-channel": [0.0, 0.0]}  # sum |W - deq|^2, sum |W|^2
    weight_map, shard, size, names, n8, total = {}, {}, 0, [], 0, 0

    def flush():
        nonlocal shard, size
        if shard:
            name = f"model-{len(names) + 1:05d}.safetensors"
            save_file(shard, os.path.join(out, name), metadata={"format": "pt"})
            for k in shard:
                weight_map[k] = name
            names.append(name)
            shard, size = {}, 0

    for path in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(path, "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                total += t.numel()
                add = {}
                if is_linear(k, t):
                    w = t.float()
                    s = (w.abs().max().clamp(min=1e-12) / FP8_MAX).float()
                    q = (w / s).to(torch.float8_e4m3fn)
                    sc = (w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX)
                    qc = (w / sc).to(torch.float8_e4m3fn)
                    ww = (w * w).sum().item()
                    err["per-tensor"][0] += ((q.float() * s - w) ** 2).sum().item()
                    err["per-channel"][0] += ((qc.float() * sc - w) ** 2).sum().item()
                    err["per-tensor"][1] += ww
                    err["per-channel"][1] += ww
                    add[k] = q.contiguous()
                    add[k[: -len(".weight")] + ".weight_scale"] = s.reshape(1).contiguous()
                    n8 += t.numel()
                    del w, q, qc, sc
                else:
                    add[k] = t.contiguous()
                for kk, tt in add.items():
                    nb = tt.numel() * tt.element_size()
                    if size and size + nb > SHARD:
                        flush()
                    shard[kk] = tt
                    size += nb
    flush()
    tot = sum(os.path.getsize(os.path.join(out, n)) for n in names)
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": tot, "light": f"fp8 weight-only (per-tensor scales) cast of {src}"},
                   "weight_map": weight_map}, f, indent=2)
    for name, (e, n) in err.items():
        print(f"{name}: relative RMS weight error {(e / max(n, 1e-30)) ** 0.5:.4g}")
    print("wrote", out, f"{n8 / 1e6:.1f}M of {total / 1e6:.1f}M params in fp8,", f"{tot / 2**30:.2f} GiB in {len(names)} shard(s)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    convert(args[0], os.path.expanduser(args[1]))

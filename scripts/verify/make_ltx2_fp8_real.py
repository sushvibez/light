#!/usr/bin/env python3
"""Casts an LTX-2 DiT (LTX2VideoTransformer3DModel: Lightricks/LTX-2's
transformer/, or rootonchair/LTX-2-19b-distilled's) to a weight-only FP8
folder: the blocks' 2-D weights float8_e4m3fn with a per-tensor F32
`<name>.weight_scale` (W ~= codes * scale, amax mapped to 448); the
embeddings, caption projections, AdaLN, output head, biases, norms and
modulation tables as stored (BF16 / F32). 19.0 GB of blocks + 0.9 GB of the
rest instead of 37.8 GB; Light keeps it at 8 bits (KeepFP8) and widens per
matmul. Use it with `light video -transformer <out> Lightricks/LTX-2 ...`.

    python scripts/verify/make_ltx2_fp8_real.py rootonchair/LTX-2-19b-distilled \\
        ~/.cache/light/models/checkpoints/ltx2-distilled-fp8 [--no-scale] [--keep-download]

The source is a Hub pipeline repo (its transformer/), a local pipeline
folder or a transformer folder. From the Hub the shards are fetched one at a
time and deleted from the cache once converted (--keep-download keeps
them), so disk and host memory stay at about one 5 GB source shard plus one
4 GB output shard. Output shards are <= 4 GB with a
diffusion_pytorch_model.safetensors.index.json.
"""
import glob, json, os, shutil, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = 448.0
SHARD = 4 << 30


def cast_tensor(k, t, scaled):
    """The FP8 codes (and scale) of a block's 2-D weight, else None."""
    if not (k.startswith("transformer_blocks.") and k.endswith(".weight") and t.dim() == 2 and t.is_floating_point()):
        return None
    w = t.float()
    if not scaled:
        return w.to(torch.float8_e4m3fn), None, w
    s = (w.abs().max().clamp(min=1e-12) / FP8_MAX).float()
    return (w / s).to(torch.float8_e4m3fn), s.reshape(1), w


def shard_files(src, keep):
    """Yields ("config", path) then ("shard", path) for each source shard."""
    if os.path.isdir(src):
        d = os.path.join(src, "transformer") if os.path.isdir(os.path.join(src, "transformer")) else src
        yield "config", os.path.join(d, "config.json")
        for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            yield "shard", p
        return
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    yield "config", hf_hub_download(src, "transformer/config.json")
    try:
        idx = hf_hub_download(src, "transformer/diffusion_pytorch_model.safetensors.index.json")
        names = sorted(set(json.load(open(idx))["weight_map"].values()))
    except EntryNotFoundError:
        names = ["diffusion_pytorch_model.safetensors"]
    for n in names:
        p = hf_hub_download(src, f"transformer/{n}")
        yield "shard", p
        if not keep:
            blob = os.path.realpath(p)
            for q in {p, blob}:
                if os.path.exists(q):
                    os.remove(q)


def convert(src, out, scaled=True, keep=False):
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(os.path.join(out, "*.safetensors")):
        os.remove(old)
    weight_map, shard, size, names = {}, {}, 0, []
    n8 = total = 0
    err = [0.0, 0.0]

    def flush():
        nonlocal shard, size
        if shard:
            name = f"diffusion_pytorch_model-{len(names) + 1:05d}.safetensors"
            save_file(shard, os.path.join(out, name),
                      metadata={"format": "pt", "light": f"fp8 weight-only cast of {src}" + (" (per-tensor scales)" if scaled else "")})
            for k in shard:
                weight_map[k] = name
            names.append(name)
            shard, size = {}, 0

    def put(k, t):
        nonlocal size
        t = t.contiguous()
        nb = t.numel() * t.element_size()
        if size and size + nb > SHARD:
            flush()
        shard[k] = t
        size += nb

    for kind, path in shard_files(src, keep):
        if kind == "config":
            shutil.copy(path, os.path.join(out, "config.json"))
            continue
        print("  ", os.path.basename(path), flush=True)
        with safe_open(path, "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                total += t.numel()
                c = cast_tensor(k, t, scaled)
                if c is None:
                    put(k, t)
                    continue
                q, s, w = c
                deq = q.float() * (s if s is not None else 1.0)
                err[0] += ((deq - w) ** 2).sum().item()
                err[1] += (w * w).sum().item()
                put(k, q)
                if s is not None:
                    put(k[: -len(".weight")] + ".weight_scale", s)
                n8 += t.numel()
    flush()
    tot = sum(os.path.getsize(os.path.join(out, n)) for n in names)
    with open(os.path.join(out, "diffusion_pytorch_model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": tot}, "weight_map": weight_map}, f, indent=2)
    print(f"wrote {out}: {n8 / 1e9:.2f}B of {total / 1e9:.2f}B params in fp8, {tot / 2**30:.2f} GiB in {len(names)} shard(s), "
          f"relative RMS weight error {(err[0] / max(err[1], 1e-30)) ** 0.5:.4g}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--no-scale", action="store_true")
    ap.add_argument("--keep-download", action="store_true")
    a = ap.parse_args()
    convert(a.src, os.path.expanduser(a.out), scaled=not a.no_scale, keep=a.keep_download)

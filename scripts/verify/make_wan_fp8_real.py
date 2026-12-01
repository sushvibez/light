#!/usr/bin/env python3
"""Casts the DiT experts of a Wan2.2 A14B diffusers pipeline (or any
WanTransformer3DModel folder) to weight-only FP8 folders: the blocks' 2-D
weights float8_e4m3fn with a per-tensor F32 `<name>.weight_scale` (W ~=
codes * scale, amax mapped to 448); embeddings, output head, biases, norms
and tables as stored (BF16 / F32). Load them in place of the pipeline's
experts with `light video -transformer <out>/transformer -transformer2
<out>/transformer_2` (diffusion.WanLoadOptions.Transformer / Transformer2,
KeepFP8): 14.3 GB an expert instead of 28.6 GB.

    python scripts/verify/make_wan_fp8_real.py Wan-AI/Wan2.2-T2V-A14B-Diffusers \\
        ~/.cache/light/models/checkpoints/wan22-t2v-a14b-fp8 [--expert transformer] [--no-scale] [--keep-download]

The source is a Hub pipeline repo, a local pipeline folder (both experts,
or --expert transformer / transformer_2) or a single transformer folder
(written to <out> itself). From the Hub the shards are fetched one at a
time and deleted from the cache once converted (--keep-download keeps
them), so disk and host memory stay at about one 5 GB source shard plus
one 4 GB output shard. Output shards are <= 4 GB with a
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
    if not (k.startswith("blocks.") and k.endswith(".weight") and t.dim() == 2 and t.is_floating_point()):
        return None
    w = t.float()
    if not scaled:
        return w.to(torch.float8_e4m3fn), None, w
    s = (w.abs().max().clamp(min=1e-12) / FP8_MAX).float()
    return (w / s).to(torch.float8_e4m3fn), s.reshape(1), w


def shard_files(src, sub, keep):
    """Yields local shard paths of <src>/<sub> (downloading Hub shards one
    at a time) and the config path first as ("config", path)."""
    if os.path.isdir(src):
        d = os.path.join(src, sub) if sub and os.path.isdir(os.path.join(src, sub)) else src
        yield "config", os.path.join(d, "config.json")
        for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            yield "shard", p
        return
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from huggingface_hub.utils import EntryNotFoundError
    yield "config", hf_hub_download(src, f"{sub}/config.json")
    try:
        idx = hf_hub_download(src, f"{sub}/diffusion_pytorch_model.safetensors.index.json")
        names = sorted(set(json.load(open(idx))["weight_map"].values()))
    except EntryNotFoundError:
        names = ["diffusion_pytorch_model.safetensors"]
    for n in names:
        p = hf_hub_download(src, f"{sub}/{n}")
        yield "shard", p
        if not keep:
            blob = os.path.realpath(p)
            for q in {p, blob}:
                if os.path.exists(q):
                    os.remove(q)


def convert(src, sub, out, scaled=True, keep=False):
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(os.path.join(out, "*.safetensors")):
        os.remove(old)  # a previous conversion's shards
    weight_map, shard, size, names = {}, {}, 0, []
    n8 = total = 0
    err = [0.0, 0.0]  # sum |W - deq|^2, sum |W|^2

    def flush():
        nonlocal shard, size
        if shard:
            name = f"diffusion_pytorch_model-{len(names) + 1:05d}.safetensors"
            save_file(shard, os.path.join(out, name),
                      metadata={"format": "pt", "light": f"fp8 weight-only cast of {src} {sub}" + (" (per-tensor scales)" if scaled else "")})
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

    for kind, path in shard_files(src, sub, keep):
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


def experts(src):
    """The expert subfolders of a pipeline source, or [""] for a bare
    transformer folder."""
    if os.path.isdir(src):
        if os.path.isfile(os.path.join(src, "model_index.json")):
            return [s for s in ("transformer", "transformer_2") if os.path.isdir(os.path.join(src, s))]
        return [""]
    from huggingface_hub import hf_hub_download
    idx = json.load(open(hf_hub_download(src, "model_index.json")))
    return [s for s in ("transformer", "transformer_2") if (idx.get(s) or [None])[0]]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--expert", choices=["transformer", "transformer_2"])
    ap.add_argument("--no-scale", action="store_true")
    ap.add_argument("--keep-download", action="store_true")
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    subs = [a.expert] if a.expert else experts(a.src)
    for sub in subs:
        print("converting", a.src, sub or "(transformer folder)", flush=True)
        convert(a.src, sub, os.path.join(out, sub) if sub else out, scaled=not a.no_scale, keep=a.keep_download)

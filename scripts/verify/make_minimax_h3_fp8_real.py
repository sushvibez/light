#!/usr/bin/env python3
"""Casts a MiniMax-H3 DiT (MiniMaxH3Transformer3DModel: MiniMaxAI/MiniMax-H3's
transformer/, transformer_ref/, FL2VA/transformer/ or Ref2VA/transformer/)
to a weight-only FP8 folder for `light video -transformer <out>
MiniMaxAI/MiniMax-H3 ...` (models.LoadMiniMaxH3TransformerOpts with
KeepFP8: the linears stay at 8 bits and widen inside each matmul).

The 50 blocks' attention (to_q / to_k / to_v / to_out.0) and feed-forward
(ff.net.0.proj, ff.net.2) weights become float8_e4m3fn with a per-tensor F32
`<name>.weight_scale` (W ~= codes * scale, amax mapped to 448); the fused
ff.net.0.proj keeps one scale, which the loader gives both halves when it
splits it. Everything else is written as stored: the F32 patch / audio /
timestep modules, the BF16 context embedder, token refiner, norms, output
AdaLN and biases, and the blocks' AdaLN projections (adaln_proj.linear,
2688 -> 96768 each, 13B of the 33B parameters), which stay BF16 unless
--fp8-adaln (they are what `light video -host-adaln` keeps on the host).
About 19 GB of FP8 blocks + 26 GB of AdaLN + 0.3 GB of the rest instead of
66 GB (--fp8-adaln: about 32 GB).

    python scripts/verify/make_minimax_h3_fp8_real.py MiniMaxAI/MiniMax-H3 \\
        ~/.cache/light/models/checkpoints/minimax-h3-fp8 [--sub transformer] \\
        [--fp8-adaln] [--no-scale] [--keep-download] [--shard-bytes N]

The source is a Hub pipeline repo (its --sub folder), a local pipeline
folder or a transformer folder. From the Hub the shards are fetched one at a
time and deleted from the cache once converted (--keep-download keeps
them), so disk and host memory stay at about one 5 GB source shard plus one
output shard. Output shards are <= 4 GB (--shard-bytes) with a
diffusion_pytorch_model.safetensors.index.json. MiniMax H3 Community
License: not licensed for use in the EU, UK, South Korea or the US.
"""
import glob, json, os, shutil, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = 448.0


def is_cast(k, t, adaln):
    """Whether k is a block linear weight to store as FP8."""
    if not (k.startswith("transformer_blocks.") and k.endswith(".weight") and t.dim() == 2 and t.is_floating_point()):
        return False
    return adaln or ".adaln_proj." not in k


def cast_tensor(t, scaled):
    """The FP8 codes, scale (None without scaling) and F32 weight of t."""
    w = t.float()
    if not scaled:
        return w.to(torch.float8_e4m3fn), None, w
    s = (w.abs().max().clamp(min=1e-12) / FP8_MAX).float()
    return (w / s).to(torch.float8_e4m3fn), s.reshape(1), w


def shard_files(src, sub, keep):
    """Yields ("config", path) then ("shard", path) for each source shard."""
    if os.path.isdir(src):
        d = os.path.join(src, sub) if os.path.isdir(os.path.join(src, sub)) else src
        yield "config", os.path.join(d, "config.json")
        for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            yield "shard", p
        return
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    yield "config", hf_hub_download(src, f"{sub}/config.json")
    names = None
    for idx_name in ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"):
        try:
            idx = hf_hub_download(src, f"{sub}/{idx_name}")
            names = sorted(set(json.load(open(idx))["weight_map"].values()))
            break
        except EntryNotFoundError:
            pass
    if names is None:
        names = ["diffusion_pytorch_model.safetensors"]
    for n in names:
        p = hf_hub_download(src, f"{sub}/{n}")
        yield "shard", p
        if not keep:
            blob = os.path.realpath(p)
            for q in {p, blob}:
                if os.path.exists(q):
                    os.remove(q)


def convert(src, out, sub="transformer", adaln=False, scaled=True, keep=False, shard_bytes=4 << 30):
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(os.path.join(out, "*.safetensors")) + glob.glob(os.path.join(out, "*.index.json")):
        os.remove(old)
    weight_map, shard, size, names = {}, {}, 0, []
    n8 = total = 0
    err = [0.0, 0.0]
    note = f"fp8 weight-only cast of {src}" + (" (per-tensor scales)" if scaled else "") + (" incl. AdaLN" if adaln else "")

    def flush():
        nonlocal shard, size
        if shard:
            name = f"diffusion_pytorch_model-{len(names) + 1:05d}.safetensors"
            save_file(shard, os.path.join(out, name), metadata={"format": "pt", "light": note})
            for k in shard:
                weight_map[k] = name
            names.append(name)
            shard, size = {}, 0

    def put(k, t):
        nonlocal size
        t = t.contiguous()
        nb = t.numel() * t.element_size()
        if size and size + nb > shard_bytes:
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
                if not is_cast(k, t, adaln):
                    put(k, t)
                    continue
                q, s, w = cast_tensor(t, scaled)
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
    ap.add_argument("--sub", default="transformer")
    ap.add_argument("--fp8-adaln", action="store_true")
    ap.add_argument("--no-scale", action="store_true")
    ap.add_argument("--keep-download", action="store_true")
    ap.add_argument("--shard-bytes", type=int, default=4 << 30)
    a = ap.parse_args()
    convert(a.src, os.path.expanduser(a.out), sub=a.sub, adaln=a.fp8_adaln, scaled=not a.no_scale,
            keep=a.keep_download, shard_bytes=a.shard_bytes)

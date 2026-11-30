#!/usr/bin/env python3
"""Casts a FLUX 3 Image (Klein) transformer folder to a weight-only FP8
folder: 2-D weights float8_e4m3fn with a per-tensor F32 `<name>.weight_scale`
(W ~= codes * scale, amax mapped to 448), everything else as stored,
config.json copied. Loadable in place of the repo's transformer with
diffusion.Flux3LoadOptions{KeepFP8: true, Components: {"transformer": out}}
or `light image -transformer <out>`.

    python scripts/verify/make_flux3_fp8_real.py black-forest-labs/flux-3-image-klein \\
        ~/.cache/light/models/checkpoints/flux3-klein-fp8 [--no-scale]

The source may be a Hub repo (its transformer/ is downloaded) or a local
transformer folder. --no-scale writes a plain cast (no scales; values under
2^-6 lose precision as E4M3 subnormals). Both relative errors are printed.
"""
import glob, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = 448.0


def source_dir(src):
    if os.path.isdir(src):
        return os.path.join(src, "transformer") if os.path.isdir(os.path.join(src, "transformer")) else src
    from huggingface_hub import snapshot_download
    return os.path.join(snapshot_download(src, allow_patterns=["transformer/*"]), "transformer")


def convert(src, out, scaled=True, note="fp8 weight-only"):
    d = source_dir(src)
    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(d, "config.json"), os.path.join(out, "config.json"))
    sd, n8, total = {}, 0, 0
    err = {"scaled": [0.0, 0.0], "plain": [0.0, 0.0]}  # sum |W - deq|^2, sum |W|^2
    for shard in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(shard, "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                total += t.numel()
                if t.dim() == 2 and k.endswith(".weight") and t.is_floating_point():
                    w = t.float()
                    amax = w.abs().max().clamp(min=1e-12)
                    s = (amax / FP8_MAX).float()
                    q = (w / s).to(torch.float8_e4m3fn)
                    p = w.to(torch.float8_e4m3fn)
                    ww = (w * w).sum().item()
                    err["scaled"][0] += ((q.float() * s - w) ** 2).sum().item()
                    err["plain"][0] += ((p.float() - w) ** 2).sum().item()
                    err["scaled"][1] += ww
                    err["plain"][1] += ww
                    if scaled:
                        sd[k] = q.contiguous()
                        sd[k[: -len(".weight")] + ".weight_scale"] = s.reshape(1).contiguous()
                    else:
                        sd[k] = p.contiguous()
                    n8 += t.numel()
                else:
                    sd[k] = t.contiguous()
    path = os.path.join(out, "diffusion_pytorch_model.safetensors")
    save_file(sd, path, metadata={"format": "pt", "light": f"{note} cast of {src}" + (" (per-tensor scales)" if scaled else "")})
    for name, (e, n) in err.items():
        print(f"{name}: relative RMS weight error {(e / max(n, 1e-30)) ** 0.5:.4g}")
    print("wrote", path, f"{n8 / 1e6:.1f}M of {total / 1e6:.1f}M params in fp8,", f"{os.path.getsize(path) / 2**20:.1f} MB")
    return path


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    convert(args[0], os.path.expanduser(args[1]), scaled="--no-scale" not in sys.argv)

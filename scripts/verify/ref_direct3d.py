"""Tiny Direct3D-V3 fixture made with the release's own code (CPU, F32).

usage: python ref_direct3d.py <Direct3D-V3 checkout> <out dir> [skimage _marching_cubes_lewiner_luts.py]

Writes <out>/model.safetensors and config.json (a tiny SparseDiT: two
decoder blocks, skip connections, 4 heads of 16 so the rotary table has
unrotated pairs) and <out>/ref.safetensors:

  coords, cond, x, t     one forward's inputs (patch coordinates, image
                         tokens, noisy SDF patches, timestep)
  out                    SparseDiT.forward
  noise                  every draw sample_x0 makes (initial latents first)
  sample                 sample_x0 with 3 steps, CFG 3 in (0.1, 0.9)
  mc_sdf, mc_patches     a sparse sphere SDF and its patches
  mc_vertices, mc_faces  sparse_mc's surface_cells + get_mesh on it (no hole
                         filling: that is the CUDA extension, checked on the
                         real weights)
  aa_src, aa_32, aa_16   F.interpolate(bicubic, antialias) of 3 x 48 x 48

The flash-attn calls run as PyTorch SDPA (direct3d_backends.py).
"""

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import direct3d_backends  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
luts = sys.argv[3] if len(sys.argv) > 3 else None
direct3d_backends.install(src, stub_fill=True, luts=luts)

from safetensors.torch import save_file  # noqa: E402

from direct3d.models.sparse_dit import SparseDiT  # noqa: E402
import direct3d.schedulers.x0_prediction_sampler as x0s  # noqa: E402
from direct3d.utils import sparse_mc  # noqa: E402

os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
cfg = dict(in_channels=1, hidden_size=64, context_dim=24, depth=5, num_heads=4, patch_size=2,
           decoder_hidden_size=4, num_decoder_blocks=2, window_size=4, shift_window=2,
           time_factor=1000, qk_norm=True, qkv_bias=False)
model = SparseDiT(**cfg).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("weight") and p.dim() == 1:  # norms: away from ones
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.copy_(0.1 * torch.randn_like(p))
state = {k: v.contiguous() for k, v in model.state_dict().items()}
save_file(state, os.path.join(out, "model.safetensors"))
config = {"resolution": 16, "mc_threshold": 0.1, "image_size": 32, "denoiser": cfg,
          "sampling": {"clamp_range": [-1.0, 1.0], "steps": 3, "guidance_scale": 3.0, "cfg_interval": [0.1, 0.9]}}
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(config, f, indent=1)

# Patches of an 8^3 grid (resolution 16, patch 2), in nonzero order.
grid = 8
occ = torch.rand(grid, grid, grid) < 0.12
coords = occ.nonzero()
coords = torch.cat((torch.zeros_like(coords[:, :1]), coords), 1).int()
N = len(coords)
P3 = cfg["patch_size"] ** 3
cond = torch.randn(1, 7, cfg["context_dim"])
x = torch.randn(N, P3)
t = torch.tensor([0.37])
layout = [slice(0, N)]
with torch.no_grad():
    y = model(x, coords, layout, t, cond)

# sample_x0 with every torch.randn recorded.
draws = []


class _Torch:
    def __getattr__(self, name):
        return getattr(torch, name)

    def randn(self, *a, **k):
        r = torch.randn(*a, **k)
        draws.append(r.clone())
        return r


x0s.torch = _Torch()
g = torch.Generator().manual_seed(7)
s = config["sampling"]
sample = x0s.sample_x0(model, coords, cond, g, patch_size=cfg["patch_size"], steps=s["steps"],
                       guidance_scale=s["guidance_scale"], cfg_interval=s["cfg_interval"], resolution=16,
                       clamp_range=tuple(s["clamp_range"]))
x0s.torch = torch

# A sparse sphere SDF at resolution 16, patches near its surface.
R, p = 16, 2
idx = torch.arange(R)
X, Y, Z = torch.meshgrid(idx, idx, idx, indexing="ij")
dense = (((X - 7.3) ** 2 + (Y - 7.9) ** 2 + (Z - 6.6) ** 2).sqrt() - 4.7) / 8
pc = torch.stack(torch.meshgrid(torch.arange(R // p), torch.arange(R // p), torch.arange(R // p), indexing="ij"), -1).reshape(-1, 3)
patch_sdf = dense.reshape(R // p, p, R // p, p, R // p, p).permute(0, 2, 4, 1, 3, 5).reshape(-1, p ** 3)
keep = (patch_sdf.abs().amin(1) < 0.4) & (torch.rand(len(pc)) < 0.95)  # a few holes in the band
mc_patches, mc_sdf = pc[keep].int(), patch_sdf[keep].contiguous()
origins = mc_patches.long() * p
i = torch.arange(p ** 3)
offsets = (i // p ** 2, i // p % p, i % p)
keys = sum(origins[:, a, None] * st + 0 for a, st in enumerate((R * R, R, 1))) + sum(o * st for o, st in zip(offsets, (R * R, R, 1)))
valid = torch.ones_like(keys, dtype=torch.bool)
for a, o in enumerate(offsets):
    c = origins[:, a, None] + o
    valid &= (c >= 0) & (c < R - 1)
k, order = keys[valid].sort()
sd = mc_sdf.reshape_as(valid)[valid][order] - config["mc_threshold"]
cubes, cases = sparse_mc.surface_cells(k, sd, R)
mv, mf = sparse_mc.get_mesh(sd, k, cubes, cases, R)

# DINOv3FeatureExtractor's resize: bicubic, antialiased.
aa_src = torch.rand(1, 3, 48, 48)
aa = {f"aa_{n}": torch.nn.functional.interpolate(aa_src, size=(n, n), mode="bicubic", align_corners=False, antialias=True)[0].contiguous()
      for n in (32, 16)}

ref = {**aa, "aa_src": aa_src[0].contiguous(), "coords": coords.contiguous(), "cond": cond, "x": x, "t": t, "out": y.contiguous(),
       "noise": torch.stack(draws), "sample": sample.contiguous(),
       "mc_sdf": mc_sdf, "mc_patches": mc_patches.contiguous(),
       "mc_vertices": mv.contiguous(), "mc_faces": mf.int().contiguous()}
save_file(ref, os.path.join(out, "ref.safetensors"))
print("patches", N, "out", tuple(y.shape), "|out| max", float(y.abs().max()), "clamped", float((y.abs() == 1).float().mean()),
      "mc", tuple(mv.shape), tuple(mf.shape))

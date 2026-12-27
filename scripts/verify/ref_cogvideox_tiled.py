"""Tiny-weight reference for CogVideoX's tiled VAE decode (diffusers'
AutoencoderKLCogVideoX.enable_tiling / tiled_decode), for
models/cogvideox_test.go.

    python -I scripts/verify/ref_cogvideox_tiled.py <models/testdata/cogvideox-tiny/vae> <out dir>

Decodes seeded latents with the tiny VAE on the CPU at F32 under two tilings
and writes to <out dir>:
  z_a, video_a   5 latent frames (frame batches 3 + 2) of 7 x 9 latents,
                 tiles of 48 x 40 pixels (6 x 5 latents) with the default
                 overlaps 1/6 and 1/5: 2 x 3 tiles, the last ones partial
  z_b, video_b   3 latent frames of 7 x 10 latents, tiles of 32 x 32 pixels
                 (4 x 4 latents) overlapping by 1/4: 3 x 4 tiles
  case.json      the tilings
"""
import json
import os
import sys

import numpy as np
import torch

from diffusers import AutoencoderKLCogVideoX

vae_dir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
save = lambda name, a: np.save(os.path.join(out, name + ".npy"), np.ascontiguousarray(a, dtype=np.float32))

vae = AutoencoderKLCogVideoX.from_pretrained(vae_dir, torch_dtype=torch.float32).eval()
C = vae.config.latent_channels
cases = {
    "a": dict(frames=5, h=7, w=9, tiling=dict(tile_sample_min_height=48, tile_sample_min_width=40)),
    "b": dict(frames=3, h=7, w=10, tiling=dict(tile_sample_min_height=32, tile_sample_min_width=32,
                                                 tile_overlap_factor_height=0.25, tile_overlap_factor_width=0.25)),
}
meta = {}
g = torch.Generator().manual_seed(7)
for name, c in cases.items():
    z = torch.randn((1, C, c["frames"], c["h"], c["w"]), generator=g)
    vae.enable_tiling(**c["tiling"])
    with torch.no_grad():
        y = vae.decode(z).sample
    assert vae.use_tiling
    print(name, tuple(z.shape), "->", tuple(y.shape), flush=True)
    save("z_" + name, z.numpy())
    save("video_" + name, y.numpy())
    t = c["tiling"]
    meta[name] = {"sample_height": t["tile_sample_min_height"], "sample_width": t["tile_sample_min_width"],
                  "overlap_height": t.get("tile_overlap_factor_height", 1 / 6),
                  "overlap_width": t.get("tile_overlap_factor_width", 1 / 5), "shape": list(y.shape)}
    vae.disable_tiling()
    # Restore the defaults for the next case (enable_tiling keeps earlier settings).
    vae.tile_overlap_factor_height, vae.tile_overlap_factor_width = 1 / 6, 1 / 5
json.dump(meta, open(os.path.join(out, "case.json"), "w"), indent=1)

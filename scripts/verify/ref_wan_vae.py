#!/usr/bin/env python3
"""Tiny AutoencoderKLWan encode / decode references (diffusers 0.42.1, CPU,
F32) for models/wan_vae_test.go.

    .venv/bin/python -I scripts/verify/ref_wan_vae.py <testdata_dir>

Two seeded tiny VAEs with Wan's real topology (two temporal halvings, three
spatial ones) but base dims of 8:

  wan21: Wan2.1-style (is_residual=False, 3 channels, no patching);
         a 9-frame 32 x 32 clip, latents (4, 3, 4, 4).
  wan22: Wan2.2-TI2V-style (is_residual=True, decoder_base_dim, 12 channels
         with patch_size 2); a 9-frame 64 x 48 clip, latents (4, 3, 4, 3).

Each folder gets the save_pretrained VAE and <name>.ref.safetensors next to
it: the clip, the raw encoder output (quant_conv moments: mean then logvar,
as diffusers' _encode returns them), random latents and their decoded frames
(frame by frame with the feature cache, clamped).
"""
import os, shutil, sys
import torch
from safetensors.torch import save_file
from diffusers import AutoencoderKLWan

root = sys.argv[1]


def make(name, seed, frames, height, width, **cfg):
    torch.manual_seed(seed)
    z = cfg["z_dim"]
    v = AutoencoderKLWan(latents_mean=[0.1 * i for i in range(z)], latents_std=[1.0 + 0.1 * i for i in range(z)],
                         **cfg).eval()
    with torch.no_grad():
        for n, p in v.named_parameters():
            if "gamma" in n:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.normal_(0, 0.07)
    out = os.path.join(root, name)
    if os.path.exists(out):
        shutil.rmtree(out)
    v.save_pretrained(out, safe_serialization=True)
    torch.manual_seed(seed + 1)
    clip = torch.rand(1, 3, frames, height, width) * 2 - 1
    with torch.no_grad():
        moments = v._encode(clip)  # (1, 2z, 1 + (frames-1)/4, h, w)
        lat = torch.randn(1, z, moments.shape[2], moments.shape[3], moments.shape[4])
        video = v.decode(lat).sample  # (1, 3, 1 + 4 (T-1), H, W)
    print(name, "moments", tuple(moments.shape), "video", tuple(video.shape), video.abs().max().item())
    save_file({"clip": clip.contiguous(), "moments": moments.contiguous(), "latents": lat.contiguous(),
               "video": video.contiguous()}, os.path.join(root, name + ".ref.safetensors"))
    print(name, "clamped", (video.abs() >= 0.9999).float().mean().item())


make("wan21", 101, 9, 32, 32, base_dim=8, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
     temperal_downsample=[False, True, True], is_residual=False)
make("wan22", 201, 9, 64, 48, base_dim=8, decoder_base_dim=12, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
     temperal_downsample=[False, True, True], is_residual=True, in_channels=12, out_channels=12, patch_size=2)

#!/usr/bin/env python3
"""Tiny random AutoencoderKLHunyuanVideo (diffusers 0.42) for
models/hunyuanvideo_vae_test.go: decode of 9 latent frames (framewise
chunks, the default) and the encoder's mean of one image, F32 on the CPU.
    python scripts/verify/ref_hunyuanvideo_vae_tiny.py
"""
import os
import torch
from safetensors.torch import save_file
from diffusers import AutoencoderKLHunyuanVideo

out = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata", "hunyuanvideo-vae-tiny")
torch.manual_seed(0)
v = AutoencoderKLHunyuanVideo(latent_channels=4, block_out_channels=(8, 8, 16, 16), layers_per_block=1,
                              norm_num_groups=4).float().eval()
with torch.no_grad():
    for p in v.parameters():
        p.copy_(torch.randn_like(p) * 0.2)
v.save_pretrained(os.path.join(out, "vae"), safe_serialization=True)
z = torch.randn(1, 4, 9, 3, 4)
img = torch.rand(1, 3, 1, 16, 24) * 2 - 1
with torch.no_grad():
    dec = v.decode(z).sample
    mean = v.encode(img).latent_dist.mode()
save_file({"z": z, "decoded": dec.contiguous(), "image": img, "mean": mean.contiguous()}, os.path.join(out, "ref.safetensors"))
print(tuple(dec.shape), tuple(mean.shape))

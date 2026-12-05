#!/usr/bin/env python3
"""Tiny reference for Wan's 3-step DMD sampler (FastVideo's WanDMDPipeline,
as FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers runs) for
diffusion/wan_dmd_test.go.

    python -I scripts/verify/ref_wan_dmd_pipe.py

FastVideo's DmdDenoisingStage written out with diffusers 0.42.1 modules on
the CPU at F32 (FastVideo itself is not needed): the tiny Wan2.2-TI2V
pipeline of ref_wan22_pipe.py (tiny UMT5, DiT and Wan2.2 VAE), text-to-video
at 96 x 64, 9 frames, no guidance, timesteps 1000, 757, 522. At each step
the DiT's output v at timestep t gives x0 = x - sigma(t) v (float64), and
before the next step x = (1 - sigma(t')) x0 + sigma(t') noise, sigma looked
up as the nearest timestep in a 1000-entry flow-match table at shift 8
(FlowMatchEulerDiscreteScheduler(shift=8), FastVideo's
DMD_TRAINING_NOISE_SHIFT). Records in diffusion/testdata/wan-dmd-tiny.ref.safetensors
the initial noise, the two re-noising draws, the latents and the video.
"""
import os

import numpy as np
import torch
from safetensors.torch import save_file
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from transformers import UMT5EncoderModel

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
td = os.path.join(root, "models", "testdata")
dd = os.path.join(root, "diffusion", "testdata")
te = UMT5EncoderModel.from_pretrained(os.path.join(td, "umt5-tiny")).eval()
tr = WanTransformer3DModel.from_pretrained(os.path.join(td, "wan-tiny", "transformer")).eval()
vae = AutoencoderKLWan.from_pretrained(os.path.join(td, "wan-vae-tiny", "wan22"), scale_factor_spatial=16).eval()

# FastVideo's FlowMatchEulerDiscreteScheduler(shift=8) tables (float32).
ts = torch.from_numpy(np.linspace(1, 1000, 1000, dtype=np.float32)[::-1].copy())
sig = ts / 1000
sig = 8.0 * sig / (1 + 7.0 * sig)
table_t = (sig * 1000).double()
sig = sig.double()


def sigma(t):
    return sig[torch.argmin((table_t - t).abs())].item()


L = 16
ids = [917, 35, 402, 88, 610, 7, 253, 999, 1]
x = torch.zeros(1, L, dtype=torch.long)
m = torch.zeros(1, L, dtype=torch.long)
x[0, :len(ids)] = torch.tensor(ids)
m[0, :len(ids)] = 1
with torch.no_grad():
    h = te(x, m).last_hidden_state[:, :len(ids)]
emb = torch.cat([h, h.new_zeros(1, L - len(ids), h.shape[2])], 1)

FR, HH, WW = 9, 64, 96
shape = (1, 4, (FR - 1) // 4 + 1, HH // 16, WW // 16)
torch.manual_seed(11)
init = torch.randn(shape)
noises = [torch.randn(shape) for _ in range(2)]
steps = [1000, 757, 522]
lat = init.clone()
with torch.no_grad():
    for i, t in enumerate(steps):
        v = tr(hidden_states=lat, timestep=torch.tensor([float(t)]), encoder_hidden_states=emb, return_dict=False)[0]
        x0 = (lat.double() - sigma(t) * v.double()).float()
        if i < len(steps) - 1:
            s = sigma(steps[i + 1])
            lat = (1 - s) * x0 + s * noises[i]
        else:
            lat = x0
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    video = vae.decode(lat / std + mean, return_dict=False)[0]
    video = (video / 2 + 0.5).clamp(0, 1)
print("sigmas", [round(sigma(t), 6) for t in steps])
refs = {"ids": torch.tensor(ids), "init": init, "noise1": noises[0], "noise2": noises[1], "latents": lat,
        "video": video}
save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(dd, "wan-dmd-tiny.ref.safetensors"))
for k, v in refs.items():
    print(k, tuple(v.shape))

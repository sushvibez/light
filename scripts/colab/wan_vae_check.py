#!/usr/bin/env python3
"""Wan VAE real-weight references (Colab, CPU or GPU, F32).

    python scripts/colab/wan_vae_check.py <out_dir> [wan21|wan22 ...]

Downloads only the vae/ folder of
  wan21  Wan-AI/Wan2.1-T2V-1.3B-Diffusers  (16 channels, 4 x 8 x 8, ~0.5 GB)
  wan22  Wan-AI/Wan2.2-TI2V-5B-Diffusers   (48 channels, 4 x 16 x 16, patch 2)
into <out_dir>/<name>/ and runs diffusers' AutoencoderKLWan in F32 on a
deterministic 17-frame 256 x 256 clip (moving smooth gradients and a disc,
in [-1, 1]): the raw encoder moments (_encode: first frame, then chunks of
4) and the decode of the posterior mean (frame by frame with the feature
cache). <out_dir>/<name>.ref.safetensors holds clip, moments and video;
models/wan_vae_real_test.go (LIGHT_WAN_VAE_REF=<out_dir>) loads the same
folders with Light and compares. WAN_VAE_SRC=<folder with <name>/ VAE
folders> skips the download (a dry run on the tiny test fixtures:
WAN_VAE_SRC=models/testdata/wan-vae-tiny).
"""
import math, os, sys, time

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from diffusers import AutoencoderKLWan

REPOS = {"wan21": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "wan22": "Wan-AI/Wan2.2-TI2V-5B-Diffusers"}
out = sys.argv[1]
names = sys.argv[2:] or list(REPOS)
os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
# True F32: PyTorch lets cuDNN convolutions use TF32 by default (10-bit
# mantissa inputs), which moves the VAE's moments by ~3e-2.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
SRC = os.environ.get("WAN_VAE_SRC")


def clip(frames=17, size=256):
    t = torch.arange(frames, dtype=torch.float64).view(frames, 1, 1)
    y = torch.linspace(0, 1, size, dtype=torch.float64).view(1, size, 1)
    x = torch.linspace(0, 1, size, dtype=torch.float64).view(1, 1, size)
    r = torch.sin(2 * math.pi * (x + 0.03 * t)) * 0.6 + 0.2 * y
    g = torch.cos(2 * math.pi * (y - 0.02 * t)) * 0.5
    cx, cy = 0.3 + 0.02 * t, 0.5 + 0.1 * torch.sin(0.3 * t)
    disc = (((x - cx) ** 2 + (y - cy) ** 2) < 0.02).double()
    b = 0.8 * disc - 0.4 * (1 - disc) * x
    full = torch.zeros(frames, size, size, dtype=torch.float64)
    v = torch.stack([r + full, g + full, b + full], 0).clamp(-1, 1)  # (3, F, H, W)
    return v.unsqueeze(0).float()


for name in names:
    dst = os.path.join(out, name)
    if SRC:
        dst = os.path.join(SRC, name)
    else:
        local = snapshot_download(REPOS[name], allow_patterns=["vae/*"], local_dir=os.path.join(out, "_hf_" + name))
        if not os.path.exists(dst):
            os.symlink(os.path.join(local, "vae"), dst)
    vae = AutoencoderKLWan.from_pretrained(dst, torch_dtype=torch.float32).to(dev).eval()
    x = clip()
    with torch.no_grad():
        t0 = time.time()
        moments = vae._encode(x.to(dev))
        t1 = time.time()
        mean = moments[:, : vae.config.z_dim]
        video = vae.decode(mean).sample
        t2 = time.time()
    mse = ((video.cpu() - x) ** 2).mean().item()
    print(f"{name}: moments {tuple(moments.shape)} encode {t1 - t0:.1f}s, video {tuple(video.shape)} decode "
          f"{t2 - t1:.1f}s, reconstruction PSNR {10 * math.log10(4 / mse):.2f} dB")
    save_file({"clip": x.contiguous(), "moments": moments.cpu().contiguous(), "video": video.cpu().contiguous()},
              os.path.join(out, name + ".ref.safetensors"))

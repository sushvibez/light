#!/usr/bin/env python3
"""Per-kernel profile and step time of one guided UNet step in diffusers
(TF32 off), the reference for Light's SD UNet speed work.

    python scripts/colab/sd_unet_profile.py [sd15|sdxl] [f32|bf16] [size]

One step = one batch-2 UNet forward (uncond + cond, as the pipelines run
CFG). Prints the median of 10 synchronized forwards and torch.profiler's
CUDA kernel table for one forward.
"""
import sys, time

import torch
from diffusers import UNet2DConditionModel
from torch.profiler import ProfilerActivity, profile

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
model = sys.argv[1] if len(sys.argv) > 1 else "sd15"
dt = {"f32": torch.float32, "bf16": torch.bfloat16}[sys.argv[2] if len(sys.argv) > 2 else "f32"]
repo = {"sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5", "sdxl": "stabilityai/stable-diffusion-xl-base-1.0"}[model]
size = int(sys.argv[3]) if len(sys.argv) > 3 else (512 if model == "sd15" else 1024)
kw = {}
if model == "sdxl":  # fp16 files, upcast for F32 (as Light loads them)
    kw["variant"] = "fp16"
unet = UNet2DConditionModel.from_pretrained(repo, subfolder="unet", torch_dtype=dt, **kw).to("cuda").eval()
g = torch.Generator("cpu").manual_seed(0)
x = torch.randn(2, unet.config.in_channels, size // 8, size // 8, generator=g).to("cuda", dt)
ctx = torch.randn(2, 77, unet.config.cross_attention_dim, generator=g).to("cuda", dt)
t = torch.tensor(501, device="cuda")
add = {}
if model == "sdxl":
    add = {"added_cond_kwargs": {"text_embeds": torch.randn(2, 1280, generator=g).to("cuda", dt),
                                 "time_ids": torch.tensor([[size, size, 0, 0, size, size]] * 2, device="cuda", dtype=dt)}}


def fwd():
    with torch.no_grad():
        return unet(x, t, encoder_hidden_states=ctx, **add).sample


for _ in range(3):
    fwd()
torch.cuda.synchronize()
ts = []
for _ in range(10):
    t0 = time.perf_counter()
    fwd()
    torch.cuda.synchronize()
    ts.append(time.perf_counter() - t0)
ts.sort()
print(f"{model} {dt} {size}: batch-2 UNet forward median {ts[len(ts) // 2] * 1e3:.1f} ms (min {ts[0] * 1e3:.1f})", flush=True)
print("attention processor:", type(next(iter(unet.attn_processors.values()))).__name__)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    fwd()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=45, max_name_column_width=110))

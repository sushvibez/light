#!/usr/bin/env python3
"""Real-weight reference for the restyle path (ROADMAP 1.4 item 5):
SD-Turbo / SDXL-Turbo image-to-image against diffusers, for
models/sd_restyle_real_test.go (TestSDRestyleRealMatchesDiffusers).

    python -I scripts/verify/ref_sd_restyle_real.py <out dir> <repo> <photo> [steps] [strength]

repo: stabilityai/sd-turbo (the plain F32 files, as Light's SD loader reads)
or stabilityai/sdxl-turbo (the fp16 variant, as Light's SDXL loader reads,
upcast to F32). The photo is centre-cropped and resized to 512 x 512
(frame.png, the frame both sides read). diffusers' image-to-image pipeline
runs in F32 (TF32 off) on CUDA with guidance 0 and the repo's scheduler
(SD-Turbo: Euler, SDXL-Turbo: Euler ancestral, both "trailing"); the
initial noise and each step's ancestral noise are drawn here and written
(noise.f32, step_noise.f32) with the output image.f32 (1, 3, 512, 512) in
[0, 1] and ref.json. Then, for speed, the same pipeline in F16 times
20 frames after 3 warm-ups (ms per frame in ref.json).
"""
import json, os, sys, time

import numpy as np
import torch
from PIL import Image

out, repo, photo = sys.argv[1], sys.argv[2], sys.argv[3]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
strength = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
xl = "xl" in repo.lower()
W = H = 512
prompt = "a video game frame, oil painting style"

im = Image.open(photo).convert("RGB")
s = min(im.size)
im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width - s) // 2 + s, (im.height - s) // 2 + s))
im = im.resize((W, H), Image.BICUBIC)
im.save(os.path.join(out, "frame.png"))
frame = Image.open(os.path.join(out, "frame.png")).convert("RGB")

import diffusers
from diffusers import AutoPipelineForImage2Image
import diffusers.schedulers.scheduling_euler_ancestral_discrete as m_ea

kw = dict(variant="fp16") if xl else {}
t0 = time.time()
pipe = AutoPipelineForImage2Image.from_pretrained(repo, torch_dtype=torch.float32, **kw).to(dev)
pipe.set_progress_bar_config(disable=True)
t_load = time.time() - t0
print(repo, type(pipe).__name__, type(pipe.scheduler).__name__, dict(pipe.scheduler.config).get("timestep_spacing"))

step_noise = []
gen_step = torch.Generator().manual_seed(1234 + 1000)


def draw(shape, generator=None, device=None, dtype=None, layout=None):
    z = torch.randn(shape, generator=gen_step)
    step_noise.append(z)
    return z.to(device=device, dtype=dtype or torch.float32)


m_ea.randn_tensor = draw
torch.manual_seed(1234)
noise = torch.randn(1, 4, H // 8, W // 8)
mod = sys.modules[type(pipe).__module__]
orig = mod.randn_tensor
mod.randn_tensor = lambda shape, generator=None, device=None, dtype=None, layout=None: noise.clone().to(device=device, dtype=dtype)
# The frame's latent: the VAE's mean (latent_dist.mode(), as Light's
# VAEEncoder.Mode), not a draw from latent_dist.
orig_rl = mod.retrieve_latents
mod.retrieve_latents = lambda enc, generator=None, sample_mode="sample": orig_rl(enc, generator, "argmax")
t0 = time.time()
with torch.no_grad():
    img = pipe(prompt=prompt, image=frame, num_inference_steps=steps, strength=strength, guidance_scale=0.0,
               height=H, width=W, output_type="pt").images
t_f32 = time.time() - t0
mod.randn_tensor, mod.retrieve_latents = orig, orig_rl
m_ea.randn_tensor = diffusers.utils.torch_utils.randn_tensor
img = img.float().cpu()
noise.numpy().astype("<f4").tofile(os.path.join(out, "noise.f32"))
if step_noise:
    torch.cat([z.reshape(-1) for z in step_noise]).numpy().astype("<f4").tofile(os.path.join(out, "step_noise.f32"))
img.numpy().astype("<f4").tofile(os.path.join(out, "image.f32"))
Image.fromarray((img[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, "diffusers.png"))
print("F32 run", round(t_f32, 2), "s;", len(step_noise), "step noises; image mean", round(img.mean().item(), 5))

ref = {"repo": repo, "prompt": prompt, "width": W, "height": H, "steps": steps, "strength": strength,
       "step_noises": len(step_noise), "seconds": {"load": round(t_load, 1), "f32_frame": round(t_f32, 2)}}
del pipe
torch.cuda.empty_cache() if dev == "cuda" else None
if dev == "cuda":
    p16 = AutoPipelineForImage2Image.from_pretrained(repo, torch_dtype=torch.float16, variant="fp16").to(dev)
    p16.set_progress_bar_config(disable=True)
    g = torch.Generator(dev).manual_seed(0)
    with torch.no_grad():
        for _ in range(3):
            p16(prompt=prompt, image=frame, num_inference_steps=steps, strength=strength, guidance_scale=0.0, generator=g)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            p16(prompt=prompt, image=frame, num_inference_steps=steps, strength=strength, guidance_scale=0.0, generator=g)
        torch.cuda.synchronize()
    ref["diffusers_fp16_ms_per_frame"] = round((time.time() - t0) / 20 * 1000, 1)
    print("diffusers F16:", ref["diffusers_fp16_ms_per_frame"], "ms per 512 x 512 frame (prompt encoded each frame)")
json.dump(ref, open(os.path.join(out, "ref.json"), "w"), indent=1)

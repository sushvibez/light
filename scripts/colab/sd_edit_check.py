#!/usr/bin/env python3
"""SD 1.5 editing real-weight references (Colab GPU, diffusers F32, TF32
off) for models/sd_edit_real_test.go.

    python scripts/colab/sd_edit_check.py <out_dir>

At 512 x 512, 20 DDIM steps (the SD 1.5 scheduler config as DDIM),
guidance 7.5, from saved noise and the VAE's mode latents:
  1. text-to-image with stable-diffusion-v1-5/stable-diffusion-v1-5; the
     result (rounded to 8 bits) is the init picture, sd_edit_init.png;
  2. inpainting with stable-diffusion-v1-5/stable-diffusion-inpainting
     (StableDiffusionInpaintPipeline, 9-channel UNet, strength 1) of a
     centre rectangle (sd_edit_mask.png);
  3. ControlNet with lllyasviel/sd-controlnet-canny on SD 1.5
     (StableDiffusionControlNetPipeline, scale 1): the canny edges of the
     init picture (cv2.Canny 100 / 200, sd_edit_control.png).
<out_dir>/sd_edit.ref.safetensors holds the noise and images,
sd_edit.ref.json the settings and per-step times. Then, on the same
machine:

    LIGHT_SD_EDIT_REF=<out_dir> go test ./models -run TestSDEditRealMatchesDiffusers -v -timeout 1h
"""
import json, os, sys, time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import save_file
import diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_inpaint as m_inp
from diffusers import (ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline,
                       StableDiffusionInpaintPipeline, StableDiffusionPipeline)

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
BASE, INP, CN = ("stable-diffusion-v1-5/stable-diffusion-v1-5", "stable-diffusion-v1-5/stable-diffusion-inpainting",
                 "lllyasviel/sd-controlnet-canny")
S, STEPS, G = 512, 20, 7.5
P_T2I = "a photo of a corgi sitting on a wooden park bench, sunny day, detailed"
P_INP = "a photo of a ginger cat sitting on a wooden park bench, sunny day, detailed"
P_CN = "a watercolor painting of a corgi on a park bench"
m_inp.retrieve_latents = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
tensors, meta = {}, {"size": S, "steps": STEPS, "guidance": G, "prompts": {"t2i": P_T2I, "inpaint": P_INP, "control": P_CN}}


def noise(seed):
    g = torch.Generator("cpu").manual_seed(seed)
    return torch.randn(1, 4, S // 8, S // 8, generator=g)


def timed(name, pipe, **kw):
    ts = []

    def cb(p, i, t, k):
        torch.cuda.synchronize()
        ts.append(time.perf_counter())
        return k
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        img = pipe(height=S, width=S, num_inference_steps=STEPS, guidance_scale=G, output_type="pt",
                   callback_on_step_end=cb, **kw).images
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    steps = np.diff([t0] + ts)
    meta[name] = {"total_s": total, "step_s": float(np.median(steps[1:])) if len(steps) > 1 else float(steps[0])}
    print(name, tuple(img.shape), "mean", img.mean().item(), "step", meta[name]["step_s"], "s, total", total, "s",
          flush=True)
    tensors[name] = img[0].float().cpu().contiguous()
    return img[0]


sched = DDIMScheduler.from_pretrained(BASE, subfolder="scheduler")
pipe = StableDiffusionPipeline.from_pretrained(BASE, scheduler=sched, safety_checker=None, requires_safety_checker=False,
                                               torch_dtype=torch.float32).to(dev)
n = noise(1)
tensors["t2i_noise"] = n
img = timed("t2i", pipe, prompt=P_T2I, latents=n.to(dev))
init = Image.fromarray((img.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8))
init.save(os.path.join(out, "sd_edit_init.png"))
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rectangle((150, 120, 370, 420), fill=255)
mask.save(os.path.join(out, "sd_edit_mask.png"))
edges = cv2.Canny(np.asarray(init), 100, 200)
ctl = Image.fromarray(np.stack([edges] * 3, -1))
ctl.save(os.path.join(out, "sd_edit_control.png"))

cn = ControlNetModel.from_pretrained(CN, torch_dtype=torch.float32).to(dev)
cpipe = StableDiffusionControlNetPipeline(**pipe.components, controlnet=cn)
n = noise(3)
tensors["control_noise"] = n
timed("control", cpipe, prompt=P_CN, image=ctl, controlnet_conditioning_scale=1.0, latents=n.to(dev))
del cpipe, cn, pipe
torch.cuda.empty_cache()

ipipe = StableDiffusionInpaintPipeline.from_pretrained(INP, scheduler=DDIMScheduler.from_pretrained(INP, subfolder="scheduler"),
                                                       safety_checker=None, requires_safety_checker=False,
                                                       torch_dtype=torch.float32).to(dev)
# Its F32 weights are .bin only (Light reads safetensors): keep a safetensors copy.
ipipe.save_pretrained(os.path.join(out, "inpainting"), safe_serialization=True)
n = noise(2)
tensors["inpaint_noise"] = n
m_inp.randn_tensor = lambda shape, generator=None, device=None, dtype=None, layout=None: n.to(device=device, dtype=dtype)
timed("inpaint", ipipe, prompt=P_INP, image=init, mask_image=mask, strength=1.0)

save_file(tensors, os.path.join(out, "sd_edit.ref.safetensors"))
json.dump(meta, open(os.path.join(out, "sd_edit.ref.json"), "w"), indent=1)
print(json.dumps(meta))

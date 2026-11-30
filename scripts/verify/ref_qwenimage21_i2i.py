#!/usr/bin/env python3
"""Qwen-Image 2.1 image-to-image (SDEdit) reference for
diffusion/qwenimage21_test.go (TestQwenImage21Img2ImgTiny).

    .venv/bin/python scripts/verify/ref_qwenimage21_i2i.py <diffusion/testdata> <out.json>

diffusers has no QwenImage21 img2img pipeline, so this runs
FluxImg2ImgPipeline's recipe through QwenImage21Pipeline on the tiny
pipeline of ref_qwenimage21_pipe.py: an RGBA init image (written here,
96 x 64 with an alpha ramp, so no resize) is preprocessed and VAE-encoded
the pipeline's own way (image_processor.preprocess, _encode_vae_image:
mode, latents mean / std), noised with scale_noise at the strength point
(get_timesteps: t_start = int(n - n * strength)), and the pipeline runs from
those packed latents with its schedule cut after set_timesteps.
"""
import functools, json, os, sys
import numpy as np
import torch
from PIL import Image
from diffusers import QwenImage21Pipeline
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift
from transformers import AutoProcessor

td, out_json = sys.argv[1], sys.argv[2]
repo = "Qwen/Qwen-Image-2.1"
W, H, steps, strength = 96, 64, 4, 0.6
yy, xx = np.mgrid[0:H, 0:W]
rgba = np.stack([xx * 2, yy * 3, ((xx // 8 + yy // 8) % 2) * 255, 255 - xx * 2], -1).astype(np.uint8)
img_path = os.path.join(td, "qwenimage21-i2i.png")
Image.fromarray(rgba, "RGBA").save(img_path)
init = Image.open(img_path)

pipe = QwenImage21Pipeline.from_pretrained(os.path.join(td, "qwenimage21-tiny-pipe"),
                                           processor=AutoProcessor.from_pretrained(repo, subfolder="processor"),
                                           torch_dtype=torch.float32)
Z, h, w = pipe.latent_channels, H // 16, W // 16
start = int(max(steps - min(steps * strength, steps), 0))
torch.manual_seed(111)
noise = torch.randn(1, Z, h, w)
with torch.no_grad():
    px = pipe.image_processor.preprocess(init, width=W, height=H).unsqueeze(2)
    z = pipe._encode_vae_image(px, None)[:, :, 0]
    sc = pipe.scheduler.config
    mu = calculate_shift(h * w, sc.get("base_image_seq_len", 256), sc.get("max_image_seq_len", 4096),
                         sc.get("base_shift", 0.5), sc.get("max_shift", 1.15))
    pipe.scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
    s = pipe.scheduler.sigmas[start]
    lat = s * noise + (1 - s) * z
    orig = pipe.scheduler.set_timesteps

    @functools.wraps(orig)
    def cut(*a, **k):
        orig(*a, **k)
        pipe.scheduler.timesteps = pipe.scheduler.timesteps[start:]
        pipe.scheduler.sigmas = pipe.scheduler.sigmas[start:]
    pipe.scheduler.set_timesteps = cut
    packed = lat.reshape(1, Z, h * w).transpose(1, 2)
    img = pipe(prompt="a red cube on a blue table, studio light", height=H, width=W, num_inference_steps=steps,
               latents=packed, output_type="pt").images
print("input", tuple(px.shape), "start", start, "sigma", float(s), "image", tuple(img.shape), "mean", img.mean().item())
r = lambda a: [round(v, 7) for v in a.flatten().tolist()]
json.dump({"width": W, "height": H, "steps": steps, "strength": strength, "noise": r(noise),
           "noise_shape": list(noise.shape), "z": r(z), "image": r(img), "image_shape": list(img.shape)},
          open(out_json, "w"))

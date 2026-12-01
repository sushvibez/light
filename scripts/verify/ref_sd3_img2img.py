#!/usr/bin/env python3
"""Tiny StableDiffusion3Img2ImgPipeline reference (diffusers, CPU, F32) for
diffusion/sd3_test.go (TestSD3Img2ImgTinyMatchesDiffusers).

    python -I scripts/verify/ref_sd3_img2img.py <diffusion/testdata>

Uses <diffusion/testdata>/sd3-tiny-pipe (scripts/verify/ref_sd3_pipe.py).
The init image is the top-left 32 x 24 of flux2-ref.png (written as
sd3-init.png, so no resize). The VAE encode takes the latent mode (as
Light) and the noise is injected. Runs 4 steps at strength 0.6 (2 run)
with guidance 4.5 and an empty negative prompt, and at strength 1.0
without guidance (SD3.5 Large Turbo style, 2 steps). Writes
sd3-tiny-img2img.json.
"""
import json, os, sys
import torch
from PIL import Image
import diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3_img2img as m
from diffusers import StableDiffusion3Img2ImgPipeline

td = sys.argv[1]
W, H, max_len, prompt = 32, 24, 16, "a red cube on a blue table"
init = Image.open(os.path.join(td, "flux2-ref.png")).convert("RGB").crop((0, 0, W, H))
init.save(os.path.join(td, "sd3-init.png"))
m.retrieve_latents = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
torch.manual_seed(5)
noise = torch.randn(1, 16, H // 2, W // 2)
m.randn_tensor = lambda shape, generator=None, device=None, dtype=None: noise.clone()
pipe = StableDiffusion3Img2ImgPipeline.from_pretrained(os.path.join(td, "sd3-tiny-pipe"), torch_dtype=torch.float32)
r = lambda a: [round(v, 7) for v in a.flatten().tolist()]
res = {"prompt": prompt, "height": H, "width": W, "max_seq_len": max_len, "noise": r(noise),
       "noise_shape": list(noise.shape), "runs": []}
for steps, strength, g in ((4, 0.6, 4.5), (2, 1.0, 1.0)):
    with torch.no_grad():
        img = pipe(prompt, image=init, negative_prompt="", height=H, width=W, num_inference_steps=steps,
                   strength=strength, guidance_scale=g, max_sequence_length=max_len, output_type="pt").images
    res["runs"].append({"steps": steps, "strength": strength, "guidance": g, "image": r(img)})
    print(steps, strength, g, tuple(img.shape), img.mean().item())
json.dump(res, open(os.path.join(td, "sd3-tiny-img2img.json"), "w"))

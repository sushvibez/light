#!/usr/bin/env python3
"""Tiny Wan2.2 I2V-A14B first + last frame reference (diffusers 0.42.1, CPU,
F32) for diffusion/wan22_a14b_test.go: WanImageToVideoPipeline(image=...,
last_image=...) on the tiny two-expert I2V pipeline that
ref_wan22_a14b_pipe.py writes (diffusion/testdata/wan22-a14b-i2v-tiny-pipe,
with the tiny UMT5 and Wan2.1 VAE of models/testdata), same prompt ids,
noise (its saved init), size and guidance.

    python -I scripts/verify/ref_wan22_flf.py

Writes diffusion/testdata/wan22-tiny-last.png (the first frame mirrored and
darkened) and diffusion/testdata/wan22-a14b-flf.ref.safetensors:

  flf_condition     [mask, latent of image, black frames, last image]
                    (1, 8, 3, 8, 12): the mask's last latent frame is 1 in
                    channel 3 only (the last pixel frame);
  flf_step{i}       latents after each step; flf_latents, flf_video.
"""
import os

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline, WanTransformer3DModel
from transformers import UMT5EncoderModel

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..", "..")
td = os.path.join(root, "models", "testdata")
dd = os.path.join(root, "diffusion", "testdata")
pd = os.path.join(dd, "wan22-a14b-i2v-tiny-pipe")
te = UMT5EncoderModel.from_pretrained(os.path.join(td, "umt5-tiny")).eval()
vae = AutoencoderKLWan.from_pretrained(os.path.join(td, "wan-vae-tiny", "wan21")).eval()
t1 = WanTransformer3DModel.from_pretrained(os.path.join(pd, "transformer")).eval()
t2 = WanTransformer3DModel.from_pretrained(os.path.join(pd, "transformer_2")).eval()
sch = UniPCMultistepScheduler.from_pretrained(os.path.join(pd, "scheduler"))
pipe = WanImageToVideoPipeline(tokenizer=None, text_encoder=te, vae=vae, scheduler=sch, transformer=t1,
                               transformer_2=t2, image_encoder=None, image_processor=None, boundary_ratio=0.9)
prev = load_file(os.path.join(dd, "wan22-a14b-tiny.ref.safetensors"))

L = 16
ids, neg = prev["ids"].tolist(), prev["neg_ids"].tolist()


def embeds(tok):
    x = torch.zeros(1, L, dtype=torch.long)
    m = torch.zeros(1, L, dtype=torch.long)
    x[0, :len(tok)] = torch.tensor(tok)
    m[0, :len(tok)] = 1
    with torch.no_grad():
        h = te(x, m).last_hidden_state
    h = h[:, :len(tok)]
    return torch.cat([h, h.new_zeros(1, L - len(tok), h.shape[2])], 1)


FR, HH, WW, STEPS = 9, 64, 96, 4
img = Image.open(os.path.join(dd, "wan22-tiny-image.png")).convert("RGB")
last = Image.fromarray((np.asarray(img)[:, ::-1] * 0.6).astype(np.uint8))
last_path = os.path.join(dd, "wan22-tiny-last.png")
last.save(last_path)
last = Image.open(last_path).convert("RGB")
lat = prev["init"]
kw = dict(prompt_embeds=embeds(ids), negative_prompt_embeds=embeds(neg), height=HH, width=WW, num_frames=FR,
          num_inference_steps=STEPS, guidance_scale=5.0, guidance_scale_2=3.0, max_sequence_length=L, image=img,
          last_image=last)
refs, steps = {}, {}


def on_step(p, i, t, cb):
    steps[i] = cb["latents"].clone()
    return cb


with torch.no_grad():
    refs["flf_latents"] = pipe(latents=lat.clone(), output_type="latent", callback_on_step_end=on_step, **kw).frames
    refs["flf_video"] = pipe(latents=lat.clone(), output_type="pt", **kw).frames.permute(0, 2, 1, 3, 4)
    a = pipe.video_processor.preprocess(img, height=HH, width=WW).float()
    b = pipe.video_processor.preprocess(last, height=HH, width=WW).float()
    _, cond = pipe.prepare_latents(a, 1, 4, HH, WW, FR, torch.float32, "cpu", None, lat.clone(), b)
    refs["flf_condition"] = cond
for i, s in steps.items():
    refs[f"flf_step{i}"] = s
for k, v in refs.items():
    refs[k] = v.contiguous()
    print(k, tuple(v.shape))
print("mask last frame", cond[0, :4, -1, 0, 0].tolist())
save_file(refs, os.path.join(dd, "wan22-a14b-flf.ref.safetensors"))

#!/usr/bin/env python3
"""Tiny Wan2.2-TI2V references (diffusers 0.42.1, CPU, F32) for
diffusion/wan22_test.go and models/wan_test.go.

    python -I scripts/verify/ref_wan22_pipe.py

Builds diffusion/testdata/wan22-tiny-pipe (model_index.json and the
scheduler; the test links in the weights below): a WanPipeline with
expand_timesteps (as Wan-AI/Wan2.2-TI2V-5B-Diffusers ships it) from the
tiny UMT5 (models/testdata/umt5-tiny), the tiny Wan DiT
(models/testdata/wan-tiny/transformer: 4 latent channels) and the tiny
Wan2.2 VAE (models/testdata/wan-vae-tiny/wan22: z 4, patch 2; its config's
scale_factor_spatial set to the real 16), flow UniPC at shift 5. Records
in diffusion/testdata/wan22-tiny.ref.safetensors, from fixed prompt ids
(embeddings built as _get_t5_prompt_embeds does) and saved noise, at
96 x 64, 9 frames, 4 steps, guidance 5:

  t2v_*  WanPipeline: per-token timesteps all t; latents and video in [0, 1];
  i2v_*  WanImageToVideoPipeline from the same folder on
         diffusion/testdata/wan22-tiny-image.png (96 x 64: no resize):
         first-frame latent conditioning, the first frame's timestep 0;
  resize_* the same image resized to 128 x 80 by diffusers' VideoProcessor
         (Pillow Lanczos, 8 bits) in [-1, 1].

Also models/testdata/wan-tiny/ref_frames.json: the tiny DiT on a batch of
two with per-token timesteps that are per latent frame (frame 0 at 0, the
rest at 937 / 250), as the TI2V pipelines pass them.
"""
import json, os, shutil

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from diffusers import (AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline, WanPipeline,
                       WanTransformer3DModel)
from transformers import UMT5EncoderModel

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
td = os.path.join(root, "models", "testdata")
dd = os.path.join(root, "diffusion", "testdata")
te = UMT5EncoderModel.from_pretrained(os.path.join(td, "umt5-tiny")).eval()
tr = WanTransformer3DModel.from_pretrained(os.path.join(td, "wan-tiny", "transformer")).eval()
vae = AutoencoderKLWan.from_pretrained(os.path.join(td, "wan-vae-tiny", "wan22"), scale_factor_spatial=16).eval()
sch = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000,
                              flow_shift=5.0)

# 1. The DiT with per-frame timesteps.
torch.manual_seed(43)
B, C, F, H, W, L = 2, 4, 5, 8, 8, 16
x = torch.randn(B, C, F, H, W)
txt = torch.randn(B, L, 64)
txt[1, 9:] = 0
per_frame = torch.tensor([[0.0] + [937.0] * (F - 1), [0.0] + [250.0] * (F - 1)])  # (B, F)
ts = per_frame[:, :, None].expand(B, F, (H // 2) * (W // 2)).reshape(B, -1)  # (B, S) as the pipelines build it
with torch.no_grad():
    out = tr(hidden_states=x, timestep=ts, encoder_hidden_states=txt, return_dict=False)[0]
print("dit", tuple(out.shape), out.abs().max().item())
f = lambda t: [round(v, 7) for v in t.flatten().tolist()]
json.dump({"shape": list(x.shape), "L": L, "text_dim": 64, "frame_timesteps": f(per_frame), "latents": f(x),
           "text": f(txt), "out": f(out)}, open(os.path.join(td, "wan-tiny", "ref_frames.json"), "w"))

# 2. The pipeline.
pipe_dir = os.path.join(dd, "wan22-tiny-pipe")
pipe = WanPipeline(tokenizer=None, text_encoder=te, vae=vae, scheduler=sch, transformer=tr, expand_timesteps=True)
if os.path.exists(pipe_dir):
    shutil.rmtree(pipe_dir)
pipe.save_pretrained(pipe_dir, safe_serialization=True)

L = 16
ids = [917, 35, 402, 88, 610, 7, 253, 999, 1]
neg = [5, 77, 1]


def embeds(tok):
    x = torch.zeros(1, L, dtype=torch.long)
    m = torch.zeros(1, L, dtype=torch.long)
    x[0, :len(tok)] = torch.tensor(tok)
    m[0, :len(tok)] = 1
    with torch.no_grad():
        h = te(x, m).last_hidden_state
    h = h[:, :len(tok)]
    return torch.cat([h, h.new_zeros(1, L - len(tok), h.shape[2])], 1)


FR, HH, WW = 9, 64, 96
torch.manual_seed(7)
lat = torch.randn(1, 4, (FR - 1) // 4 + 1, HH // 16, WW // 16)
kw = dict(prompt_embeds=embeds(ids), negative_prompt_embeds=embeds(neg), height=HH, width=WW, num_frames=FR,
          num_inference_steps=4, guidance_scale=5.0, max_sequence_length=L)
refs = {"ids": torch.tensor(ids), "neg_ids": torch.tensor(neg), "init": lat.clone()}
with torch.no_grad():
    refs["t2v_latents"] = pipe(latents=lat.clone(), output_type="latent", **kw).frames
    refs["t2v_video"] = pipe(latents=lat.clone(), output_type="pt", **kw).frames.permute(0, 2, 1, 3, 4)

# A smooth seeded image (gradients plus noise), exactly the output size.
rng = np.random.default_rng(5)
yy, xx = np.mgrid[0:HH, 0:WW]
img = np.stack([xx / WW, yy / HH, 0.5 + 0.5 * np.sin((xx + yy) / 9.0)], -1) * 200 + rng.integers(0, 55, (HH, WW, 3))
img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
img.save(os.path.join(dd, "wan22-tiny-image.png"))
i2v = WanImageToVideoPipeline.from_pretrained(pipe_dir, text_encoder=te, tokenizer=None)
assert i2v.config.expand_timesteps
with torch.no_grad():
    refs["i2v_latents"] = i2v(image=img, latents=lat.clone(), output_type="latent", **kw).frames
    refs["i2v_video"] = i2v(image=img, latents=lat.clone(), output_type="pt", **kw).frames.permute(0, 2, 1, 3, 4)
    refs["resize"] = i2v.video_processor.preprocess(img, height=80, width=128)  # (1, 3, 80, 128) in [-1, 1]
for k, v in refs.items():
    refs[k] = v.contiguous()
    print(k, tuple(v.shape))
save_file(refs, os.path.join(dd, "wan22-tiny.ref.safetensors"))
# The weights are the fixtures above: the test assembles the folder from them.
for sub in ("text_encoder", "transformer", "vae"):
    shutil.rmtree(os.path.join(pipe_dir, sub))

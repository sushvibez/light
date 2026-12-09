#!/usr/bin/env python3
"""Tiny-weight reference for OOTDiffusion (levihsu/OOTDiffusion, CC BY-NC-SA 4.0).

Usage: python -I ref_ootd.py <OOTDiffusion checkout> <light repo root>

Run with the OOTDiffusion code's own classes (diffusers 0.24, as its
requirements pin; transformers for the CLIP parts), F32 on the CPU. Writes
diffusion/testdata/ootd-tiny/ for models/ootd_test.go:

- checkpoints/ootd/: the layout of the Hub repo with tiny parts. vae,
  text_encoder and tokenizer are copies of models/testdata/sd-tiny-pipe's;
  ootd_hd/checkpoint-36000/unet_garm and unet_vton are seeded random
  UNetGarm2DConditionModel / UNetVton2DConditionModel (2 levels of 64
  channels, cross-attention width 32); scheduler/ holds OOTDiffusion's
  DPMSolverMultistepScheduler config, which inference_ootd_*.py turns into
  UniPCMultistepScheduler.from_config (Karras sigmas).
- clip/: a tiny CLIPVisionModelWithProjection and its CLIPImageProcessor
  (32 px), standing in for openai/clip-vit-large-patch14.
- person.png, garment.png, mask.png (32 x 48) and the masked person as
  run_ootd.py makes it (Image.composite of the 127 grey over the mask).
- ref.safetensors and ref.json: the prompt embeddings (hd: the text
  encoder on [BOS, EOS] with position 1 replaced by the CLIP image
  embedding; dc: [BOS, category, EOS] then the image embedding), the
  outfitting UNet's self-attention inputs (the fused features), the first
  raw vton UNet output, the latents after every step and the images, for
  OotdPipeline.__call__ at image guidance 2.0, 4 UniPC steps, from recorded
  initial noise.
"""
import json
import os
import shutil
import sys
import types

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

ootd_root, light = sys.argv[1:3]
pkg = types.ModuleType("pipelines_ootd")
pkg.__path__ = [os.path.join(ootd_root, "ootd", "pipelines_ootd")]
sys.modules["pipelines_ootd"] = pkg
from pipelines_ootd.pipeline_ootd import OotdPipeline  # noqa: E402
from pipelines_ootd.unet_garm_2d_condition import UNetGarm2DConditionModel  # noqa: E402
from pipelines_ootd.unet_vton_2d_condition import UNetVton2DConditionModel  # noqa: E402
from diffusers import AutoencoderKL, UniPCMultistepScheduler  # noqa: E402
from transformers import (CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionConfig,  # noqa: E402
                          CLIPVisionModelWithProjection)

torch.set_grad_enabled(False)
out = os.path.join(light, "diffusion", "testdata", "ootd-tiny")
tiny = os.path.join(light, "models", "testdata", "sd-tiny-pipe")
if os.path.exists(out):
    shutil.rmtree(out)
ck = os.path.join(out, "checkpoints", "ootd")
for sub in ("vae", "text_encoder", "tokenizer"):
    shutil.copytree(os.path.join(tiny, sub), os.path.join(ck, sub))
os.makedirs(os.path.join(ck, "scheduler"))
sched_cfg = {  # checkpoints/ootd/scheduler/scheduler_config.json of levihsu/OOTDiffusion
    "_class_name": "DPMSolverMultistepScheduler", "_diffusers_version": "0.20.0.dev0", "algorithm_type": "dpmsolver++",
    "beta_end": 0.012, "beta_schedule": "scaled_linear", "beta_start": 0.00085, "clip_sample": False,
    "dynamic_thresholding_ratio": 0.995, "lambda_min_clipped": float("-inf"), "lower_order_final": True,
    "num_train_timesteps": 1000, "prediction_type": "epsilon", "sample_max_value": 1.0, "set_alpha_to_one": False,
    "skip_prk_steps": True, "solver_order": 2, "solver_type": "midpoint", "steps_offset": 1, "thresholding": False,
    "timestep_spacing": "leading", "trained_betas": None, "use_karras_sigmas": True, "variance_type": None}
with open(os.path.join(ck, "scheduler", "scheduler_config.json"), "w") as f:
    json.dump(sched_cfg, f, indent=2)

# 64 channels: two per GroupNorm group. With one (32 channels) the
# classifier-free half, whose garment latents are zeros, makes every channel
# constant, and GroupNorm of a constant channel only amplifies rounding.
ucfg = dict(sample_size=16, layers_per_block=1, block_out_channels=(64, 64),
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=32, attention_head_dim=8, norm_num_groups=32)
unets = os.path.join(ck, "ootd_hd", "checkpoint-36000")
torch.manual_seed(501)
garm = UNetGarm2DConditionModel(in_channels=4, out_channels=4, **ucfg).eval()
torch.manual_seed(502)
vton = UNetVton2DConditionModel(in_channels=8, out_channels=4, **ucfg).eval()
with torch.no_grad():
    # The classifier-free garment latents are zeros, so conv_in makes each
    # of their channels its bias; spread the biases so that the two
    # channels of every GroupNorm group differ well.
    b = torch.empty(64)
    b[0::2] = torch.linspace(-0.6, 0.6, 32)
    b[1::2] = b[0::2] + 0.3 * torch.sign(torch.randn(32))
    garm.conv_in.bias.copy_(b)
    # keep the random noise prediction about unit scale
    vton.conv_out.weight.mul_(0.1)
    vton.conv_out.bias.mul_(0.1)
garm.save_pretrained(os.path.join(unets, "unet_garm"), safe_serialization=True)
vton.save_pretrained(os.path.join(unets, "unet_vton"), safe_serialization=True)

clip_dir = os.path.join(out, "clip")
torch.manual_seed(503)
venc = CLIPVisionModelWithProjection(CLIPVisionConfig(
    hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=8,
    projection_dim=32, hidden_act="quick_gelu")).eval()
with torch.no_grad():  # transformers' init is tiny (std 0.02); make the embedding count
    for p in venc.parameters():
        p.add_(0.05 * torch.randn_like(p))
venc.save_pretrained(clip_dir, safe_serialization=True)
proc = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
proc.save_pretrained(clip_dir)

vae = AutoencoderKL.from_pretrained(os.path.join(ck, "vae")).eval()
te = CLIPTextModel.from_pretrained(os.path.join(ck, "text_encoder")).eval()
tok = CLIPTokenizer.from_pretrained(os.path.join(ck, "tokenizer"))
sched = UniPCMultistepScheduler.from_config(sched_cfg)

# Inputs: run_ootd.py resizes both pictures to the model size and greys the
# mask on the person (mask_gray is 127 where the mask is set).
W, H = 32, 48
rng = np.random.default_rng(504)
yy, xx = np.mgrid[0:H, 0:W]
person = np.stack([120 + 80 * np.sin(xx / 4.0), 60 + 3 * yy, 200 - 4 * xx], -1) + rng.integers(0, 30, (H, W, 3))
garment = np.stack([200 - 3 * yy, 50 + 4 * xx, 90 + 60 * np.cos(yy / 3.0)], -1) + rng.integers(0, 30, (H, W, 3))
m = np.zeros((H, W), np.uint8)
m[12:38, 6:26] = 255
m[20:30, 2:6] = 255
Image.fromarray(np.clip(person, 0, 255).astype(np.uint8)).save(os.path.join(out, "person.png"))
Image.fromarray(np.clip(garment, 0, 255).astype(np.uint8)).save(os.path.join(out, "garment.png"))
Image.fromarray(m).save(os.path.join(out, "mask.png"))
model_img = Image.open(os.path.join(out, "person.png")).convert("RGB")
cloth_img = Image.open(os.path.join(out, "garment.png")).convert("RGB")
mask = Image.open(os.path.join(out, "mask.png"))
mask_gray = Image.fromarray((np.array(mask) // 255 * 127).astype(np.uint8))
masked_vton_img = Image.composite(mask_gray, model_img, mask)
masked_vton_img.save(os.path.join(out, "masked.png"))

pipe = OotdPipeline(vae=vae, text_encoder=te, tokenizer=tok, unet_garm=garm, unet_vton=vton, scheduler=sched,
                    safety_checker=None, feature_extractor=None, requires_safety_checker=False)


def tokenize(captions, max_length):  # OOTDiffusionHD.tokenize_captions
    return tok(captions, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids


ref = {}
info = {"width": W, "height": H}
pixel_values = proc(images=cloth_img, return_tensors="pt").data["pixel_values"]
prompt_image = venc(pixel_values).image_embeds.unsqueeze(1)
ref["pixel_values"] = pixel_values
ref["image_embeds"] = prompt_image[:, 0]
steps, scale = 4, 2.0
torch.manual_seed(505)
init = torch.randn(1, 4, H // 2, W // 2)
ref["init"] = init
for model_type, category in (("hd", "upperbody"), ("dc", "upperbody")):
    if model_type == "hd":  # OOTDiffusionHD.__call__
        ids = tokenize([""], 2)
        prompt_embeds = te(ids)[0]
        prompt_embeds[:, 1:] = prompt_image[:]
    else:  # OOTDiffusionDC.__call__
        ids = tokenize([category], 3)
        prompt_embeds = te(ids)[0]
        prompt_embeds = torch.cat([prompt_embeds, prompt_image], dim=1)
    info[model_type + "_ids"] = ids[0].tolist()
    ref[model_type + "_prompt"] = prompt_embeds.clone()
    feats, raw, lats = [], [], []
    hg = garm.register_forward_hook(lambda mod, a, o: feats.extend(o[1]))
    hv = vton.register_forward_hook(lambda mod, a, o: raw.append(o[0].clone()))

    def on_step(p, i, t, kw):
        lats.append(kw["latents"].clone())
        return {}

    img = pipe(prompt_embeds=prompt_embeds, image_garm=cloth_img, image_vton=masked_vton_img, mask=mask,
               image_ori=model_img, num_inference_steps=steps, image_guidance_scale=scale, latents=init.clone(),
               output_type="pt", callback_on_step_end=on_step).images
    hg.remove()
    hv.remove()
    ref[model_type + "_image"] = img[0]
    for i, z in enumerate(lats):
        ref[f"{model_type}_latents{i}"] = z
    if model_type == "hd":
        info["features"] = len(feats)
        for i, f in enumerate(feats):
            ref[f"feature{i}"] = f
        ref["vton_out0"] = raw[0]
        info["timesteps"] = sched.timesteps.tolist()
        info["sigmas"] = sched.sigmas.tolist()
        print("features", [tuple(f.shape) for f in feats])
    print(model_type, "ids", ids[0].tolist(), "image", tuple(img.shape), img.mean().item(),
          "latents", [round(z.abs().max().item(), 4) for z in lats])
info.update(steps=steps, image_guidance=scale)
save_file({k: v.contiguous().float() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
with open(os.path.join(out, "ref.json"), "w") as f:
    json.dump(info, f, indent=1)
print("timesteps", info["timesteps"], "sigmas", [round(s, 5) for s in info["sigmas"]])

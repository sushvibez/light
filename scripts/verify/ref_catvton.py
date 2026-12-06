#!/usr/bin/env python3
"""CatVTON reference (diffusers, CPU, F32) for diffusion/catvton_test.go.

    python scripts/verify/ref_catvton.py <sd tiny pipe> <out dir> <out.json>

CatVTON (zhengchong/CatVTON, CC BY-NC-SA 4.0) is SD 1.5 inpainting with the
text cross-attention skipped and new self-attention (attn1) weights: the
person (masked) and the garment are encoded by the VAE and stacked along
the height in latent space; the UNet's 9 input channels are the noisy
latents, the mask (zeros under the garment half) and that stack; true
classifier-free guidance on the garment (unconditional: a zero garment
latent); DDIM with eta 1. This script builds out_dir as a CatVTON layout:
base/ (the tiny inpainting UNet and VAE of models/testdata/sd-tiny-pipe,
DDIM scheduler config) and mix-48k-1024/attention/model.safetensors, a
seeded perturbation of the attn1 weights saved the way CatVTON's
checkpoints are (the ModuleList of every module whose name holds "attn1",
keys "<index>.to_q.weight" ...). It then runs CatVTONPipeline.__call__'s
loop (copied from the ComfyUI_CatVTON_Wrapper copy of Zheng-Chong/CatVTON's
pipeline.py; the original repo is gone) on a 48 x 64 person, mask and
garment for 3 steps at guidance 2.5, from recorded initial noise and
recorded DDIM variance noise (eta 1). SkipAttnProcessor returns its input,
the normalised states, so each block still adds norm2(x) where the
cross-attention was. The VAE encodings take the
posterior mean where CatVTON samples (latent_dist.sample(): random; Light
takes the mean).
"""
import json, os, shutil, sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor2_0

sd, out_dir, out_json = sys.argv[1:4]
td = os.path.dirname(out_json)
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
base = os.path.join(out_dir, "base")
for sub in ("vae", "scheduler"):
    shutil.copytree(os.path.join(sd, sub), os.path.join(base, sub))
shutil.copytree(os.path.join(sd, "unet_inpaint"), os.path.join(base, "unet"))

unet = UNet2DConditionModel.from_pretrained(os.path.join(base, "unet")).eval()
vae = AutoencoderKL.from_pretrained(os.path.join(base, "vae")).eval()
sched = DDIMScheduler.from_pretrained(os.path.join(base, "scheduler"))


class Skip(torch.nn.Module):  # SkipAttnProcessor
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        return hidden_states


class Proc(torch.nn.Module):  # CatVTON's AttnProcessor2_0 is an nn.Module: it counts in named_modules
    def __call__(self, *a, **k):
        return AttnProcessor2_0()(*a, **k)


unet.set_attn_processor({n: (Proc() if n.endswith("attn1.processor") else Skip()) for n in unet.attn_processors})
attn = torch.nn.ModuleList([m for n, m in unet.named_modules() if "attn1" in n])  # get_trainable_module("attention")
torch.manual_seed(401)
with torch.no_grad():
    for p in attn.parameters():
        p.add_(0.2 * torch.randn_like(p))
ck = os.path.join(out_dir, "mix-48k-1024", "attention")
os.makedirs(ck)
# The checkpoint keeps each tensor once, under the Attention module's index.
own = {k: v.contiguous() for k, v in attn.state_dict().items() if hasattr(attn[int(k.split(".")[0])], "to_q")}
save_file(own, os.path.join(ck, "model.safetensors"))
print("attention keys", sorted(own, key=lambda k: (int(k.split(".")[0]), k))[:6], len(own))

W, H = 48, 64
rng = np.random.default_rng(402)
yy, xx = np.mgrid[0:H, 0:W]
person = np.stack([120 + 80 * np.sin(xx / 4.0), 60 + 2 * yy, 200 - 3 * xx], -1) + rng.integers(0, 30, (H, W, 3))
garment = np.stack([200 - 2 * yy, 50 + 3 * xx, 90 + 60 * np.cos(yy / 3.0)], -1) + rng.integers(0, 30, (H, W, 3))
mask = np.zeros((H, W), np.uint8)
mask[18:50, 8:40] = 255
Image.fromarray(np.clip(person, 0, 255).astype(np.uint8)).save(os.path.join(td, "catvton-person.png"))
Image.fromarray(np.clip(garment, 0, 255).astype(np.uint8)).save(os.path.join(td, "catvton-garment.png"))
Image.fromarray(mask).save(os.path.join(td, "catvton-mask.png"))
image = Image.open(os.path.join(td, "catvton-person.png")).convert("RGB")
cond = Image.open(os.path.join(td, "catvton-garment.png")).convert("RGB")
m = Image.open(os.path.join(td, "catvton-mask.png"))


def prep(i):  # prepare_image
    return torch.from_numpy(np.array(i.convert("RGB"))[None].transpose(0, 3, 1, 2).astype(np.float32)) / 127.5 - 1.0


def prep_mask(i):  # prepare_mask_image
    a = torch.from_numpy(np.array(i.convert("L"))[None, None].astype(np.float32) / 255.0)
    a[a < 0.5] = 0
    a[a >= 0.5] = 1
    return a


def enc(x):  # compute_vae_encodings, posterior mean
    return vae.encode(x).latent_dist.mode() * vae.config.scaling_factor


steps, guidance, eta = 3, 2.5, 1.0
with torch.no_grad():
    image_t, cond_t, mask_t = prep(image), prep(cond), prep_mask(m)
    masked_latent = enc(image_t * (mask_t < 0.5))
    condition_latent = enc(cond_t)
    mask_latent = torch.nn.functional.interpolate(mask_t, size=masked_latent.shape[-2:], mode="nearest")
    cat = torch.cat([masked_latent, condition_latent], dim=-2)
    mcat = torch.cat([mask_latent, torch.zeros_like(mask_latent)], dim=-2)
    torch.manual_seed(403)
    latents = torch.randn(cat.shape)
    init = latents.clone()
    sched.set_timesteps(steps)
    latents = latents * sched.init_noise_sigma
    cat = torch.cat([torch.cat([masked_latent, torch.zeros_like(condition_latent)], dim=-2), cat])
    mcat = torch.cat([mcat] * 2)
    noises, eps0 = [], None
    for i, t in enumerate(sched.timesteps):
        x = sched.scale_model_input(torch.cat([latents] * 2), t)
        pred = unet(torch.cat([x, mcat, cat], dim=1), t, encoder_hidden_states=None, return_dict=False)[0]
        u, c = pred.chunk(2)
        pred = u + guidance * (c - u)
        if eps0 is None:
            eps0 = pred.clone()
        z = torch.randn(latents.shape)
        noises.append(z)
        latents = sched.step(pred, t, latents, eta=eta, variance_noise=z).prev_sample
    final = latents.split(latents.shape[-2] // 2, dim=-2)[0]
    img = (vae.decode(final / vae.config.scaling_factor).sample / 2 + 0.5).clamp(0, 1)
r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
print("timesteps", sched.timesteps.tolist(), "latents", tuple(init.shape), "image", tuple(img.shape), img.mean().item())
json.dump({"width": W, "height": H, "steps": steps, "guidance": guidance, "eta": eta,
           "timesteps": sched.timesteps.tolist(), "init": r(init), "init_shape": list(init.shape),
           "noises": [r(z) for z in noises], "masked_latent": r(masked_latent), "condition_latent": r(condition_latent),
           "eps0": r(eps0), "image": r(img[0]), "image_shape": list(img[0].shape)}, open(out_json, "w"))

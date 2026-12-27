"""CogVideoX-5B-I2V's and 1.5-5B-I2V's whole run at F32 with diffusers, for the
whole-run bar of diffusion/cogvideox_i2v_real_test.go.

usage: ref_cogvideox_i2v_real_f32.py <the I2V folder> <out dir of ref_cogvideox_i2v_real.py>

Runs CogVideoXImageToVideoPipeline with every model at F32 (no TF32) from the
BF16 reference's own image, noise, posterior noise draw and BF16 text states,
with its settings, and writes <out>/cog.ref32.safetensors (latents, with
CogVideoX 1.5's padding frames) and <out>/frames_f32run.npy (1, 3, F, H, W)
in [0, 1]. The VAE tiles its decode when the reference did (the image's
encode stays whole).
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

import diffusers.models.autoencoders.vae as vae_mod
from diffusers import CogVideoXImageToVideoPipeline

repo, out = sys.argv[1], sys.argv[2]
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
meta = json.load(open(os.path.join(out, "cog.ref.json")))
ref = load_file(os.path.join(out, "cog.ref.safetensors"))
dev = "cuda"
pipe = CogVideoXImageToVideoPipeline.from_pretrained(repo, torch_dtype=torch.float32, text_encoder=None)
pipe.transformer.to(dev)
pipe.vae.to(dev)
eps = ref["image_eps"]
vae_mod.randn_tensor = lambda shape, generator=None, device=None, dtype=None, **k: eps.to(device, dtype).reshape(shape)
t0 = time.time()
with torch.no_grad():
    lat = pipe(image=Image.open(meta["image"]).convert("RGB"), prompt_embeds=ref["pos_bf16"].to(dev),
               negative_prompt_embeds=ref["neg_bf16"].to(dev), height=meta["height"], width=meta["width"],
               num_frames=meta["frames"], num_inference_steps=meta["steps"], guidance_scale=meta["guidance"],
               use_dynamic_cfg=True, latents=ref["noise"].to(dev), output_type="latent", return_dict=False)[0]
torch.cuda.synchronize()
loop = time.time() - t0
pipe.transformer.to("cpu")
torch.cuda.empty_cache()
if meta.get("vae_tiling"):
    pipe.vae.enable_tiling()
extra = lat.shape[1] - ((meta["frames"] - 1) // 4 + 1)
with torch.no_grad():
    vid = pipe.decode_latents(lat[:, extra:])  # without CogVideoX 1.5's padding frames
v = ((vid.float() + 1) / 2).clamp(0, 1).cpu()
np.save(os.path.join(out, "frames_f32run.npy"), v.numpy().astype(np.float32))
save_file({"latents": lat.float().cpu().contiguous()}, os.path.join(out, "cog.ref32.safetensors"))
r = lambda a, b: float((a - b).norm() / b.norm())
v16 = torch.from_numpy(np.load(os.path.join(out, "frames_bf16.npy")))
print(f"F32 run: {meta['steps']} steps in {loop:.0f} s; the BF16 run's latents {r(ref['latents'], lat.cpu()):.4g} "
      f"from it, frames {float((v16 - v).abs().mean()):.4g} on average")

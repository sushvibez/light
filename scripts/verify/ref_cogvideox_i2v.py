"""Tiny-weight CogVideoX image-to-video and 2B references (zai-org/CogVideoX-5b-I2V,
zai-org/CogVideoX-2b) for models/cogvideox_test.go and diffusion/cogvideox_test.go.

    python -I scripts/verify/ref_cogvideox_i2v.py <models/testdata/cogvideox-tiny/vae> <out dir>

With diffusers' own classes on the CPU at F32, writes to <out dir>:
  i2v/                   a seeded tiny CogVideoXTransformer3DModel as the 5B-I2V
                         (in_channels doubled, RoPE and a learned position
                         table, every parameter and the table randomised)
  sincos/                a tiny one as the 2B (sin-cos positions, no RoPE)
  x_i2v, ctx, out_i2v    an I2V forward at the training frame count (the table)
  x_i2v5, out_i2v5       one at 2 latent frames (diffusers' sin-cos fallback)
  x_sc, out_sc           a 2B forward at the training size
  x_sc2, out_sc2         a 2B forward at another size (the table recomputed)
  img, mom_img           the tiny VAE's encoder on one frame: the posterior's
                         mean and log-variance
  clip, mom_clip         and on 17 frames (diffusers' frame batches 9 and 8)
  image.png              a 48x32 first frame
  noise, pos, neg        CogVideoXImageToVideoPipeline's denoise loop on
                         given latents and text states (output_type="latent"),
                         3 DDIM steps, guidance 6, dynamic CFG:
  image_eps              the posterior sample's noise draw
  image_latents          the image latents the pipeline built
  i2v_ddim               the final latents
  case.json              the settings
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

import diffusers.models.autoencoders.vae as vae_mod
from diffusers import (AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXImageToVideoPipeline,
                       CogVideoXTransformer3DModel)

vae_dir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
save = lambda name, a: np.save(os.path.join(out, name + ".npy"), np.ascontiguousarray(a, dtype=np.float32))

C, L, t = 4, 7, 637


def tiny(seed, **kw):
    torch.manual_seed(seed)
    tr = CogVideoXTransformer3DModel(
        num_attention_heads=2, attention_head_dim=16, out_channels=C, time_embed_dim=24, text_embed_dim=12,
        num_layers=2, sample_width=6, sample_height=4, sample_frames=9, patch_size=2, max_text_seq_length=L, **kw,
    ).eval()
    with torch.no_grad():
        for name, p in tr.named_parameters():
            if "norm" in name and p.dim() == 1 and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.1 * torch.randn_like(p))
        if kw.get("use_learned_positional_embeddings"):
            pe = tr.patch_embed.pos_embedding
            pe.copy_(0.5 * torch.randn_like(pe))
    return tr


i2v = tiny(0, in_channels=2 * C, use_rotary_positional_embeddings=True, use_learned_positional_embeddings=True)
i2v.save_pretrained(os.path.join(out, "i2v"), safe_serialization=True)
sc = tiny(3, in_channels=C, use_rotary_positional_embeddings=False)
sc.save_pretrained(os.path.join(out, "sincos"), safe_serialization=True)

vae = AutoencoderKLCogVideoX.from_pretrained(vae_dir).eval()
sched_cfg = dict(beta_end=0.012, beta_schedule="scaled_linear", beta_start=0.00085, clip_sample=False,
                 num_train_timesteps=1000, prediction_type="v_prediction", rescale_betas_zero_snr=True,
                 set_alpha_to_one=True, snr_shift_scale=1.0, steps_offset=0, timestep_spacing="trailing")
pipe = CogVideoXImageToVideoPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=i2v,
                                     scheduler=CogVideoXDDIMScheduler(**sched_cfg))

torch.manual_seed(2)
ctx = torch.randn(1, L, 12)
save("ctx", ctx)
with torch.no_grad():
    for name, F, H, W, m, rope in [("i2v", 3, 4, 6, i2v, True), ("i2v5", 2, 4, 6, i2v, True),
                                   ("sc", 3, 4, 6, sc, False), ("sc2", 2, 6, 8, sc, False)]:
        x = torch.randn(1, F, m.config.in_channels, H, W)
        emb = pipe._prepare_rotary_positional_embeddings(H * 8, W * 8, F, torch.device("cpu")) if rope else None
        y = m(hidden_states=x, encoder_hidden_states=ctx, timestep=torch.tensor([t]), image_rotary_emb=emb,
              return_dict=False)[0]
        save("x_" + name, x)
        save("out_" + name, y)

# The VAE encoder.
with torch.no_grad():
    img = torch.rand(1, 3, 1, 32, 48) * 2 - 1
    clip = torch.rand(1, 3, 17, 32, 48) * 2 - 1
    save("img", img); save("mom_img", vae.encode(img).latent_dist.parameters)
    save("clip", clip); save("mom_clip", vae.encode(clip).latent_dist.parameters)

# The image-to-video loop.
rgb = (torch.rand(32, 48, 3) * 255).round().to(torch.uint8).numpy()
Image.fromarray(rgb).save(os.path.join(out, "image.png"))
F, steps, g = 3, 3, 6.0
noise = torch.randn(1, F, C, 4, 6)
pos, neg = torch.randn(1, L, 12), torch.randn(1, L, 12)
save("noise", noise); save("pos", pos); save("neg", neg)
draws, captured = [], {}
orig_randn, orig_prep = vae_mod.randn_tensor, pipe.prepare_latents


def record(*a, **k):
    r = orig_randn(*a, **k)
    draws.append(r.clone())
    return r


def prep(*a, **k):
    lat, il = orig_prep(*a, **k)
    captured["image_latents"] = il.clone()
    return lat, il


vae_mod.randn_tensor, pipe.prepare_latents = record, prep
with torch.no_grad():
    lat = pipe(image=Image.open(os.path.join(out, "image.png")).convert("RGB"), prompt_embeds=pos,
               negative_prompt_embeds=neg, height=32, width=48, num_frames=(F - 1) * 4 + 1, num_inference_steps=steps,
               guidance_scale=g, use_dynamic_cfg=True, latents=noise.clone(), output_type="latent", return_dict=False,
               generator=torch.Generator().manual_seed(5))[0]
vae_mod.randn_tensor = orig_randn
assert len(draws) == 1, len(draws)
save("image_eps", draws[0]); save("image_latents", captured["image_latents"]); save("i2v_ddim", lat)
case = {"t": t, "steps": steps, "guidance": g, "timesteps": [int(v) for v in pipe.scheduler.timesteps],
        "scheduler": sched_cfg, "scaling_factor": vae.config.scaling_factor}
json.dump(case, open(os.path.join(out, "case.json"), "w"), indent=1)
print("wrote", out, "i2v", tuple(lat.shape), "eps", tuple(draws[0].shape))

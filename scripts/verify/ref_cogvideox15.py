"""Tiny-weight CogVideoX 1.5 references (zai-org/CogVideoX1.5-5B and -5B-I2V)
for models/cogvideox_test.go and diffusion/cogvideox_test.go.

    python -I scripts/verify/ref_cogvideox15.py <models/testdata/cogvideox-tiny/vae> <out dir>

With diffusers' own classes on the CPU at F32, writes to <out dir>:
  t2v/                  a seeded tiny CogVideoXTransformer3DModel as the 1.5
                        (patch_size_t 2, a Linear patch embedding, patch_bias
                        false, RoPE on the patch grid's slice positions)
  i2v/                  the same as the 1.5-I2V (in_channels doubled, the ofs
                        embedding)
  vae/                  the tiny VAE with invert_scale_latents, as the 1.5's
  ctx                   text states for the forwards
  x_t2v, out_t2v        a forward of 4 latent frames on a 2 x 3 patch grid
                        (smaller than the 4 x 6 training grid: the slice)
  x_i2v, out_i2v        an I2V forward of 2 latent frames, ofs 2
  noise, pos, neg       the pipelines' loops (3 DDIM steps, guidance 6,
                        dynamic CFG) on 9 frames: 3 latent frames padded to 4
  t2v_ddim              CogVideoXPipeline's final latents (with the padding)
  t2v_video             its decoded clip (1, 3, 9, H, W) in [0, 1] (the
                        padding frame dropped)
  image.png, image_eps  CogVideoXImageToVideoPipeline's first frame and the
                        posterior sample's noise draw
  image_latents         the image latents it built
  i2v_ddim              its final latents
  case.json             the settings
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

import diffusers.models.autoencoders.vae as vae_mod
from diffusers import (AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXImageToVideoPipeline,
                       CogVideoXPipeline, CogVideoXTransformer3DModel)

vae_dir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
save = lambda name, a: np.save(os.path.join(out, name + ".npy"), np.ascontiguousarray(a, dtype=np.float32))

C, L, t = 4, 7, 637


def tiny(seed, **kw):
    torch.manual_seed(seed)
    tr = CogVideoXTransformer3DModel(
        num_attention_heads=2, attention_head_dim=16, out_channels=C, time_embed_dim=24, text_embed_dim=12,
        num_layers=2, sample_width=12, sample_height=8, sample_frames=9, patch_size=2, patch_size_t=2,
        patch_bias=False, max_text_seq_length=L, use_rotary_positional_embeddings=True,
        use_learned_positional_embeddings=False, **kw,
    ).eval()
    with torch.no_grad():
        for name, p in tr.named_parameters():
            if "norm" in name and p.dim() == 1 and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.1 * torch.randn_like(p))
    return tr


t2v = tiny(0, in_channels=C)
t2v.save_pretrained(os.path.join(out, "t2v"), safe_serialization=True)
i2v = tiny(1, in_channels=2 * C, ofs_embed_dim=24)  # = time_embed_dim, as the release (512)
i2v.save_pretrained(os.path.join(out, "i2v"), safe_serialization=True)
vae = AutoencoderKLCogVideoX.from_pretrained(vae_dir, invert_scale_latents=True).eval()
vae.save_pretrained(os.path.join(out, "vae"), safe_serialization=True)

sched_cfg = dict(beta_end=0.012, beta_schedule="scaled_linear", beta_start=0.00085, clip_sample=False,
                 num_train_timesteps=1000, prediction_type="v_prediction", rescale_betas_zero_snr=True,
                 set_alpha_to_one=True, snr_shift_scale=1.0, steps_offset=0, timestep_spacing="trailing")
pipe = CogVideoXPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=t2v,
                         scheduler=CogVideoXDDIMScheduler(**sched_cfg))
ipipe = CogVideoXImageToVideoPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=i2v,
                                      scheduler=CogVideoXDDIMScheduler(**sched_cfg))

# Forwards with the pipelines' RoPE tables.
torch.manual_seed(2)
ctx = torch.randn(1, L, 12)
save("ctx", ctx)
with torch.no_grad():
    for name, F, H, W, pl, m, kw in [("t2v", 4, 4, 6, pipe, t2v, {}),
                                     ("i2v", 2, 4, 6, ipipe, i2v, {"ofs": torch.full((1,), 2.0)})]:
        x = torch.randn(1, F, m.config.in_channels, H, W)
        emb = pl._prepare_rotary_positional_embeddings(H * 8, W * 8, F, torch.device("cpu"))
        y = m(hidden_states=x, encoder_hidden_states=ctx, timestep=torch.tensor([t]), image_rotary_emb=emb,
              return_dict=False, **kw)[0]
        save("x_" + name, x)
        save("out_" + name, y)

# The loops: 9 frames are 3 latent frames, padded to 4.
frames, steps, g, H, W = 9, 3, 6.0, 4, 6
noise = torch.randn(1, 4, C, H, W)
pos, neg = torch.randn(1, L, 12), torch.randn(1, L, 12)
save("noise", noise); save("pos", pos); save("neg", neg)
common = dict(prompt_embeds=pos, negative_prompt_embeds=neg, height=H * 8, width=W * 8, num_frames=frames,
              num_inference_steps=steps, guidance_scale=g, use_dynamic_cfg=True, return_dict=False)
with torch.no_grad():
    lat = pipe(latents=noise.clone(), output_type="latent", **common)[0]
    vid = pipe(latents=noise.clone(), output_type="pt", **common)[0]  # (1, F, 3, H, W) in [0, 1]
save("t2v_ddim", lat)
save("t2v_video", vid.permute(0, 2, 1, 3, 4))

rgb = (torch.rand(H * 8, W * 8, 3) * 255).round().to(torch.uint8).numpy()
Image.fromarray(rgb).save(os.path.join(out, "image.png"))
draws, captured = [], {}
orig_randn, orig_prep = vae_mod.randn_tensor, ipipe.prepare_latents


def record(*a, **k):
    r = orig_randn(*a, **k)
    draws.append(r.clone())
    return r


def prep(*a, **k):
    lt, il = orig_prep(*a, **k)
    captured["image_latents"] = il.clone()
    return lt, il


vae_mod.randn_tensor, ipipe.prepare_latents = record, prep
with torch.no_grad():
    ilat = ipipe(image=Image.open(os.path.join(out, "image.png")).convert("RGB"), latents=noise.clone(),
                 output_type="latent", generator=torch.Generator().manual_seed(5), **common)[0]
vae_mod.randn_tensor = orig_randn
assert len(draws) == 1, len(draws)
save("image_eps", draws[0]); save("image_latents", captured["image_latents"]); save("i2v_ddim", ilat)
case = {"t": t, "frames": frames, "steps": steps, "guidance": g, "width": W * 8, "height": H * 8,
        "timesteps": [int(v) for v in pipe.scheduler.timesteps], "scheduler": sched_cfg}
json.dump(case, open(os.path.join(out, "case.json"), "w"), indent=1)
print("wrote", out, "t2v", tuple(lat.shape), "video", tuple(vid.shape), "i2v", tuple(ilat.shape),
      "image latents", tuple(captured["image_latents"].shape))

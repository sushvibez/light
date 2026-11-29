#!/usr/bin/env python3
"""Wan2.1-T2V-1.3B in BF16 with diffusers (Colab GPU), from the F32
reference of wan_t2v_check.py, for diffusion/wan_real_test.go's 16-bit
check:

    python scripts/colab/wan_t2v_bf16.py <out_dir>

Loads <out_dir>/pipe with the transformer in BF16 (the model card's
setup; the VAE stays F32) and reruns, on the reference's own F32 prompt
embeddings and noise, the transformer forward and the guided
text-to-video run. Writes <out_dir>/wan21_bf16.ref.safetensors (fwd_out,
latents, video) and wan21_bf16.ref.json (per-step time). TF32 off, as in
the F32 reference.
"""
import json, os, sys, time

import torch
from safetensors.torch import load_file, save_file
from diffusers import AutoencoderKLWan, WanPipeline

out = sys.argv[1]
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
meta = json.load(open(os.path.join(out, "wan21.ref.json")))
ref = load_file(os.path.join(out, "wan21.ref.safetensors"))
local = os.path.join(out, "pipe")
vae = AutoencoderKLWan.from_pretrained(local, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(local, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16)
pipe.transformer.to("cuda")
pipe.vae.to("cuda")
H, W, F, STEPS = meta["height"], meta["width"], meta["frames"], meta["steps"]
emb, neg = ref["embeds"].cuda().bfloat16(), ref["neg_embeds"].cuda().bfloat16()
pipe.scheduler.set_timesteps(STEPS)
with torch.no_grad():
    fwd = pipe.transformer(hidden_states=ref["fwd_latents"].cuda().bfloat16(),
                           timestep=torch.tensor([meta["fwd_timestep"]], device="cuda"),
                           encoder_hidden_states=emb, return_dict=False)[0].float().cpu()
step_at = []


def on_step(pipe_, i, t, cb):
    torch.cuda.synchronize()
    step_at.append(time.time())
    return cb


with torch.no_grad():
    t0 = time.time()
    lat = pipe(latents=ref["init"].cuda().bfloat16(), prompt_embeds=emb, negative_prompt_embeds=neg, height=H, width=W,
               num_frames=F, num_inference_steps=STEPS, guidance_scale=meta["guidance"],
               max_sequence_length=meta["max_sequence_length"], output_type="latent",
               callback_on_step_end=on_step).frames.float()
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).cuda()
    std = torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).cuda()
    vid = pipe.vae.decode(lat * std + mean, return_dict=False)[0]
    vid = (vid / 2 + 0.5).clamp(0, 1).float().cpu()
per = (step_at[-1] - step_at[0]) / (len(step_at) - 1)
print(f"bf16 t2v: {STEPS} steps, {per:.2f}s / step after the first; video {tuple(vid.shape)}")
save_file({"fwd_out": fwd.contiguous(), "latents": lat.cpu().contiguous(), "video": vid.contiguous()},
          os.path.join(out, "wan21_bf16.ref.safetensors"))
json.dump({"per_step": per, "first_step": step_at[0] - t0}, open(os.path.join(out, "wan21_bf16.ref.json"), "w"))

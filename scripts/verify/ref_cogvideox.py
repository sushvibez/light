"""Tiny-weight CogVideoX reference (zai-org/CogVideoX-5b) for
models/cogvideox_test.go and diffusion/cogvideox_test.go.

    python -I scripts/verify/ref_cogvideox.py <out dir>

Builds seeded tiny CogVideoXTransformer3DModel (RoPE on, as the 5B) and
AutoencoderKLCogVideoX from diffusers' own classes on the CPU at F32 and
writes to <out dir>:
  transformer/, vae/   the tiny models (every transformer parameter and the
                       VAE's norms randomised)
  x, ctx, out          one transformer forward (x as (1, F, C, H, W)) at t = 637
  z, video             a VAE decode of 5 latent frames (two frame batches,
                       the conv caches carried between them)
  noise, pos, neg      CogVideoXPipeline's denoise loop on given latents and
                       text states (output_type="latent"), 3 steps:
  ddim, ddim_static    CogVideoXDDIMScheduler with and without use_dynamic_cfg
  dpm, dpm_noise       CogVideoXDPMScheduler with dynamic CFG, and the noise
                       draws its steps made, in order
  case.json            the settings, the schedulers' timesteps, and, with
                       zai-org/CogVideoX-5b's spiece.model in the HF cache, the
                       ids of a prompt padded to 226 tokens
"""
import json
import os
import sys

import numpy as np
import torch
import diffusers.schedulers.scheduling_dpm_cogvideox as dpm_mod
from diffusers import (AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXDPMScheduler,
                       CogVideoXPipeline, CogVideoXTransformer3DModel)

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
save = lambda name, a: np.save(os.path.join(out, name + ".npy"), np.ascontiguousarray(a, dtype=np.float32))

C = 4
torch.manual_seed(0)
tr = CogVideoXTransformer3DModel(
    num_attention_heads=2, attention_head_dim=16, in_channels=C, out_channels=C, time_embed_dim=24,
    text_embed_dim=12, num_layers=2, sample_width=8, sample_height=8, sample_frames=9, patch_size=2,
    max_text_seq_length=7, use_rotary_positional_embeddings=True,
).eval()
with torch.no_grad():
    for name, p in tr.named_parameters():
        if "norm" in name and p.dim() == 1 and name.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        else:
            p.copy_(0.1 * torch.randn_like(p))
tr.save_pretrained(os.path.join(out, "transformer"), safe_serialization=True)

torch.manual_seed(1)
vae = AutoencoderKLCogVideoX(
    in_channels=3, out_channels=3, block_out_channels=(4, 8, 8, 8), latent_channels=C, layers_per_block=1,
    norm_num_groups=4, temporal_compression_ratio=4, sample_height=32, sample_width=48, scaling_factor=0.7,
).eval()
with torch.no_grad():
    for name, p in vae.named_parameters():
        if "norm" in name and p.dim() == 1:
            p.add_(0.2 * torch.randn_like(p))
vae.save_pretrained(os.path.join(out, "vae"), safe_serialization=True)

# One transformer forward with the pipeline's RoPE tables.
sched_cfg = dict(beta_end=0.012, beta_schedule="scaled_linear", beta_start=0.00085, clip_sample=False,
                 num_train_timesteps=1000, prediction_type="v_prediction", rescale_betas_zero_snr=True,
                 set_alpha_to_one=True, snr_shift_scale=1.0, steps_offset=0, timestep_spacing="trailing")
pipe = CogVideoXPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=tr,
                         scheduler=CogVideoXDDIMScheduler(**sched_cfg))
F, H, W, L = 3, 4, 6, 7
torch.manual_seed(2)
x = torch.randn(1, F, C, H, W)
ctx = torch.randn(1, L, 12)
t = 637
rope = pipe._prepare_rotary_positional_embeddings(H * 8, W * 8, F, torch.device("cpu"))
with torch.no_grad():
    y = tr(hidden_states=x, encoder_hidden_states=ctx, timestep=torch.tensor([t]), image_rotary_emb=rope,
           return_dict=False)[0]
save("x", x); save("ctx", ctx); save("out", y)

# A VAE decode: 5 latent frames, frame batches of 3 and 2.
z = torch.randn(1, C, 5, 2, 3)
with torch.no_grad():
    v = vae.decode(z).sample
save("z", z); save("video", v)

# The denoise loop.
steps, g = 3, 6.0
noise = torch.randn(1, F, C, H, W)
pos, neg = torch.randn(1, L, 12), torch.randn(1, L, 12)
save("noise", noise); save("pos", pos); save("neg", neg)


def run(sched, dynamic):
    pipe.scheduler = sched
    with torch.no_grad():
        lat = pipe(prompt_embeds=pos, negative_prompt_embeds=neg, height=H * 8, width=W * 8, num_frames=(F - 1) * 4 + 1,
                   num_inference_steps=steps, guidance_scale=g, use_dynamic_cfg=dynamic, latents=noise.clone(),
                   output_type="latent", return_dict=False, generator=torch.Generator().manual_seed(5))[0]
    return lat, [int(v) for v in sched.timesteps]


lat, ts = run(CogVideoXDDIMScheduler(**sched_cfg), True)
save("ddim", lat)
lat, _ = run(CogVideoXDDIMScheduler(**sched_cfg), False)
save("ddim_static", lat)

draws = []
orig = dpm_mod.randn_tensor


def record(*a, **k):
    r = orig(*a, **k)
    draws.append(r.clone())
    return r


dpm_mod.randn_tensor = record
lat, _ = run(CogVideoXDPMScheduler(**sched_cfg), True)
dpm_mod.randn_tensor = orig
save("dpm", lat); save("dpm_noise", torch.stack(draws))

case = {"t": t, "steps": steps, "guidance": g, "timesteps": ts, "draws": len(draws), "scheduler": sched_cfg}
# The prompt ids as T5Tokenizer (legacy, the release's setting) makes them:
# sentencepiece's pieces, </s>, <pad> up to 226, truncated to keep </s>.
try:
    import sentencepiece
    from huggingface_hub import hf_hub_download
    sp = sentencepiece.SentencePieceProcessor(
        model_file=hf_hub_download("zai-org/CogVideoX-5b", "tokenizer/spiece.model", local_files_only=True))

    def t5_ids(s, n=226):
        ids = sp.encode(s)[:n - 1] + [1]
        return ids + [0] * (n - len(ids))

    prompt = "A panda, dressed in a small red jacket, strums a guitar in a serene bamboo forest."
    case["prompt"] = prompt
    case["prompt_ids"] = t5_ids(prompt)
    case["long_ids"] = t5_ids(prompt * 20)
except Exception as e:  # noqa: BLE001
    print("tokenizer not cached:", e)
json.dump(case, open(os.path.join(out, "case.json"), "w"), indent=1)
print("wrote", out, "out", tuple(y.shape), "video", tuple(v.shape), "draws", len(draws), "timesteps", ts)

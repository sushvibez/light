#!/usr/bin/env python3
"""Tiny WanPipeline reference (diffusers 0.42.1, CPU, F32) for
diffusion/wan_test.go: the tiny UMT5 (models/testdata/umt5-tiny), the tiny
Wan DiT (models/testdata/wan-tiny/transformer), the tiny Wan2.1 VAE
(models/testdata/wan-vae-tiny/wan21) and Wan2.1's flow UniPC config
(shift 3), text-to-video at 64 x 64, 9 frames, 4 steps, guidance 5,
max_sequence_length 16.

    python scripts/verify/ref_wan_pipe.py <pipe_dir> <out.json>

The prompt embeddings are built from fixed token ids exactly as
_get_t5_prompt_embeds does (padded to max_length with an attention mask,
trimmed, zero-padded) and passed in, since the tiny encoder has no
tokenizer. Records the denoised latents and the decoded video in [0, 1].
"""
import json, os, shutil, sys

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
from transformers import UMT5EncoderModel

pipe_dir, out_json = sys.argv[1], sys.argv[2]
td = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata")
te = UMT5EncoderModel.from_pretrained(os.path.join(td, "umt5-tiny")).eval()
tr = WanTransformer3DModel.from_pretrained(os.path.join(td, "wan-tiny", "transformer")).eval()
vae = AutoencoderKLWan.from_pretrained(os.path.join(td, "wan-vae-tiny", "wan21")).eval()
sch = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000,
                              flow_shift=3.0)
pipe = WanPipeline(tokenizer=None, text_encoder=te, vae=vae, scheduler=sch, transformer=tr)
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


torch.manual_seed(7)
lat = torch.randn(1, 4, 3, 8, 8)
kw = dict(prompt_embeds=embeds(ids), negative_prompt_embeds=embeds(neg), height=64, width=64, num_frames=9,
          num_inference_steps=4, guidance_scale=5.0, max_sequence_length=L)
with torch.no_grad():
    out = pipe(latents=lat.clone(), output_type="latent", **kw).frames
    vid = pipe(latents=lat.clone(), output_type="pt", **kw).frames  # (1, F, 3, H, W) in [0, 1]
vid = vid.permute(0, 2, 1, 3, 4).contiguous()
print("latents", tuple(out.shape), out.abs().max().item(), "video", tuple(vid.shape), vid.mean().item())
f = lambda t: [round(v, 7) for v in t.flatten().tolist()]
json.dump({"ids": ids, "neg": neg, "L": L, "steps": 4, "guidance": 5.0, "frames": 9, "height": 64, "width": 64,
           "init": f(lat), "latents": f(out), "video_shape": list(vid.shape), "video": f(vid)}, open(out_json, "w"))

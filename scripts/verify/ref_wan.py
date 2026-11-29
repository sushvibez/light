#!/usr/bin/env python3
"""Tiny WanTransformer3DModel reference (diffusers 0.42.1, CPU, F32) for
models/wan_test.go.

    python scripts/verify/ref_wan.py <out_dir> <out.json>

A seeded 2-layer model (2 heads of 12: RoPE axes 4 / 4 / 4, dim 24, ffn 48,
4 latent channels, text_dim 64 as the tiny UMT5) run on a batch of two
5 x 8 x 8 latents at different timesteps with 16 text tokens (the second
prompt zero-padded after 9, as WanPipeline pads). Records the velocity.
"""
import json, os, shutil, sys

import torch
from diffusers import WanTransformer3DModel

out_dir, out_json = sys.argv[1], sys.argv[2]
torch.manual_seed(41)
m = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=4,
                          out_channels=4, text_dim=64, freq_dim=256, ffn_dim=48, num_layers=2, cross_attn_norm=True,
                          qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024).eval()
with torch.no_grad():
    for name, p in m.named_parameters():
        if "norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif "scale_shift_table" in name:
            p.normal_(0, 0.3)
        else:
            p.normal_(0, 0.15)
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
m.save_pretrained(out_dir, safe_serialization=True)

torch.manual_seed(42)
B, C, F, H, W, L = 2, 4, 5, 8, 8, 16
x = torch.randn(B, C, F, H, W)
txt = torch.randn(B, L, 64)
txt[1, 9:] = 0
ts = torch.tensor([937.0, 250.0])
with torch.no_grad():
    out = m(hidden_states=x, timestep=ts, encoder_hidden_states=txt, return_dict=False)[0]
print("out", tuple(out.shape), out.abs().max().item(), out.abs().mean().item())
f = lambda t: [round(v, 7) for v in t.flatten().tolist()]
json.dump({"shape": list(x.shape), "L": L, "text_dim": 64, "timesteps": ts.tolist(), "latents": f(x), "text": f(txt),
           "out": f(out)}, open(out_json, "w"))

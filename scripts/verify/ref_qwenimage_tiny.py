#!/usr/bin/env python3
"""Tiny Qwen-Image transformer reference (diffusers' QwenImageTransformer2DModel,
random weights, CPU, F32) for models/qwenimage_test.go.

    python scripts/verify/ref_qwenimage_tiny.py models/testdata

Writes qwenimage-tiny/ (config.json, diffusion_pytorch_model.safetensors) and
qwenimage-tiny.json: two calls on a target image (3 x 4 patches) and a
condition image (2 x 5 patches), without and with zero_cond_t (the same
weights: zero_cond_t adds none).
"""
import json, os, sys

import torch
from diffusers import QwenImageTransformer2DModel

td = sys.argv[1]
out = os.path.join(td, "qwenimage-tiny")
torch.manual_seed(7)
cfg = dict(patch_size=2, in_channels=16, out_channels=4, num_layers=2, attention_head_dim=16,
           num_attention_heads=2, joint_attention_dim=24, axes_dims_rope=(4, 6, 6))
m = QwenImageTransformer2DModel(**cfg).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        p.normal_(0, 0.2 if p.dim() > 1 else 0.05)
m.save_pretrained(out, safe_serialization=True)

shapes = [(1, 3, 4), (1, 2, 5)]
S = sum(f * h * w for f, h, w in shapes)
L = 7
x = torch.randn(1, S, 16)
txt = torch.randn(1, L, 24) * 2
t = 0.63
r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
res = {"shapes": shapes, "image": r(x), "text": r(txt), "text_len": L, "timestep": t}
for zero in (False, True):
    m.zero_cond_t = zero
    for b in m.transformer_blocks:
        b.zero_cond_t = zero
    with torch.no_grad():
        v = m(hidden_states=x, encoder_hidden_states=txt, encoder_hidden_states_mask=torch.ones(1, L),
              timestep=torch.tensor([t]), img_shapes=[shapes], return_dict=False)[0]
    res["v_zero_cond" if zero else "v"] = r(v)
    print("zero_cond_t", zero, tuple(v.shape), v.abs().mean().item())
json.dump(res, open(os.path.join(td, "qwenimage-tiny.json"), "w"))

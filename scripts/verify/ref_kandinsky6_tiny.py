#!/usr/bin/env python3
"""Tiny random Kandinsky6Transformer3DModel (diffusers 0.42) and its outputs
for models/kandinsky6_test.go: the released variant (ca_rope, cross_gates,
fix_modulation, token types, visual_cond), PiFlow-widened outputs, F32 on
the CPU. Cases: video + audio; video + audio with a reference frame (RoPE
time 0 again, token type 1); video only.
    python scripts/verify/ref_kandinsky6_tiny.py
"""
import json, os
import torch
from safetensors.torch import save_file
from diffusers import Kandinsky6Transformer3DModel

out = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata", "kandinsky6-tiny")
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
cfg = dict(in_visual_dim=4, out_visual_dim=8, in_text_dim=24, in_text_dim2=12, time_dim=16, patch_size=(1, 2, 2),
           model_dim=16, ff_dim=32, num_text_blocks=1, num_visual_blocks=2, axes_dims=(2, 2, 4), visual_cond=True,
           in_audio_dim=6, out_audio_dim=12, model_dim_a=16, time_dim_a=12, ff_dim_a=24, axes_dims_a=(2, 2, 4),
           audio_freqs_scaling=0.144, scale_factor=(1.0, 2.0, 2.0), text_token_padding=True, ca_rope=True,
           cross_gates=True, fix_modulation=True, visual_token_type_num_embeddings=2)
m = Kandinsky6Transformer3DModel(**cfg).float().eval()
with torch.no_grad():
    for p in m.parameters():
        p.copy_(torch.randn_like(p) * 0.3)
m.save_pretrained(os.path.join(out, "transformer"), safe_serialization=True)
T, H, W = 3, 4, 6
refs = {"video": torch.randn(1, T, H, W, 9), "audio": torch.randn(1, 5, 6), "text": torch.randn(1, 7, 24),
        "pooled": torch.randn(1, 12)}
t = torch.tensor([700.0])
with torch.no_grad():
    v, a = m(refs["video"], refs["text"], refs["pooled"], t, audio_hidden_states=refs["audio"], return_dict=False)
    refs["out_video"], refs["out_audio"] = v, a
    # A reference frame appended at RoPE time 0, token type 1.
    rv = torch.randn(1, T + 1, H, W, 9)
    pos = (torch.tensor([0, 1, 2, 0]), torch.arange(H // 2), torch.arange(W // 2))
    types = torch.tensor([[0, 0, 0, 1]])
    v2, a2 = m(rv, refs["text"], refs["pooled"], t, audio_hidden_states=refs["audio"], visual_rope_pos=pos,
               visual_token_type_ids=types, return_dict=False)
    refs["ref_video"], refs["out_ref_video"], refs["out_ref_audio"] = rv, v2, a2
    (v3,) = m(refs["video"], refs["text"], refs["pooled"], t, return_dict=False)
    refs["out_video_only"] = v3
save_file({k: x.contiguous() for k, x in refs.items()}, os.path.join(out, "ref.safetensors"))
json.dump({"t": 700.0, "rope_t": [0, 1, 2, 0], "token_types": [0, 0, 0, 1]}, open(os.path.join(out, "ref.json"), "w"))
print({k: tuple(x.shape) for k, x in refs.items()})

#!/usr/bin/env python3
"""Tiny LTX-2.3 transformer on the real run's token grid (diffusers 0.42.1,
CPU, F32) for TestLTX23GridTinyMatchesDiffusers (diffusion/ltx2_23_grid_test.go).

The tiny pipeline tests run 3 x 4 x 8 video tokens; the real check
(768x512, 49 frames) runs 7 x 16 x 24 = 2688 video tokens and 51 audio
tokens at 24 fps through the real VAE scale factors (8, 32, 32). This model
keeps 2.3's features (gated attention, prompt cross-attention modulation
with prompt_adaln, split RoPE, perturbed attention) at the real layout's
RoPE padding (video width 64: 10 frequencies x 3 axes + 2 padded, as 4096's
682 x 3 + 2; audio width 32: no padding, as 2048) and runs it on that grid,
with large modulation tables and gates, inputs with outlier tokens, at the
distilled schedule's timesteps 1000, 987.5 and 909.375.

    python -I scripts/verify/ref_ltx2_23_grid.py diffusion/testdata/ltx2.3-grid-transformer diffusion/testdata/ltx2.3-grid.npz
"""
import sys

import numpy as np
import torch
from diffusers import LTX2VideoTransformer3DModel

out_dir, out_npz = sys.argv[1:3]
torch.manual_seed(0)
tr = LTX2VideoTransformer3DModel(
    in_channels=8, out_channels=8, num_attention_heads=2, attention_head_dim=32, cross_attention_dim=64,
    vae_scale_factors=(8, 32, 32), audio_in_channels=16, audio_out_channels=16, audio_num_attention_heads=2,
    audio_attention_head_dim=16, audio_cross_attention_dim=32, num_layers=2, caption_channels=16, rope_type="split",
    gated_attn=True, audio_gated_attn=True, cross_attn_mod=True, audio_cross_attn_mod=True, perturbed_attn=True,
    use_prompt_embeddings=False).eval()
with torch.no_grad():
    for n, p in tr.named_parameters():
        if "scale_shift_table" in n or "to_gate_logits" in n:
            p.normal_(0, 1.0)
        elif n.endswith(".weight") and p.ndim == 2:
            p.mul_(2.0)  # sharper attention than the default init
tr.save_pretrained(out_dir, safe_serialization=True)

F, H, W, A, L, FPS = 7, 16, 24, 51, 32, 24.0
g = torch.Generator().manual_seed(1)
x = torch.randn(1, F * H * W, 8, generator=g)
x[0, :H * W] *= 3  # the first latent frame larger
x[0, 1000] *= 20  # outlier tokens
x[0, 2687] *= 10
ax = torch.randn(1, A, 16, generator=g) * 2
txt = torch.randn(1, L, 64, generator=g)
atxt = torch.randn(1, L, 32, generator=g)
txt[0, 3] *= 30  # an outlier text state, as the connectors' have
out = {"video_in": x, "audio_in": ax, "text": txt, "atext": atxt}
ts = [1000.0, 987.5, 909.375]
with torch.no_grad():
    for i, t in enumerate(ts):
        tt = torch.tensor([t])
        v, a = tr(hidden_states=x, audio_hidden_states=ax, encoder_hidden_states=txt, audio_encoder_hidden_states=atxt,
                  timestep=tt, sigma=tt, encoder_attention_mask=torch.ones(1, L), audio_encoder_attention_mask=torch.ones(1, L),
                  num_frames=F, height=H, width=W, fps=FPS, audio_num_frames=A, use_cross_timestep=True, return_dict=False)
        out[f"video_out{i}"], out[f"audio_out{i}"] = v, a
        print(f"t {t}: video {tuple(v.shape)} rms {v.pow(2).mean().sqrt():.4g}, audio {tuple(a.shape)}")
out["timesteps"] = torch.tensor(ts)
np.savez(out_npz, **{k: v.float().numpy() for k, v in out.items()})

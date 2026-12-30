#!/usr/bin/env python3
"""Tiny random HunyuanVideo15Transformer3DModel and AutoencoderKLHunyuanVideo15
(diffusers 0.42) and their outputs for models/hunyuanvideo15_test.go, F32 on
the CPU. Transformer cases: text-to-video with padded prompt and glyph
tokens (masks), image-to-video (image states, no glyph text), and a meanflow
(step-distilled) model with a second timestep. VAE: decode and encode in
one pass and tiled (64-pixel tiles), a clip and a single image.
    python scripts/verify/ref_hunyuanvideo15_tiny.py
"""
import os
import torch
from safetensors.torch import save_file
from diffusers import AutoencoderKLHunyuanVideo15, HunyuanVideo15Transformer3DModel
from diffusers.models.transformers.transformer_hunyuan_video15 import HunyuanVideo15ByT5TextProjection

out = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata", "hunyuanvideo15-tiny")
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)


def rand(m, s=0.2):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * s)
    return m.float().eval()


cfg = dict(in_channels=9, out_channels=4, num_attention_heads=2, attention_head_dim=8, num_layers=2, num_refiner_layers=1,
           mlp_ratio=2.0, text_embed_dim=12, text_embed_2_dim=10, image_embed_dim=6, rope_axes_dim=(2, 2, 4))


def tiny(**kw):
    m = HunyuanVideo15Transformer3DModel(**cfg, **kw)
    # The ByT5 projection's hidden width is fixed at 2048 in diffusers; a
    # narrower one keeps the fixture small (Light reads the shapes).
    m.context_embedder_2 = HunyuanVideo15ByT5TextProjection(10, 24, 16)
    return rand(m)


tr = tiny(task_type="t2v")
tr.save_pretrained(os.path.join(out, "transformer"), safe_serialization=True)
mf = tiny(task_type="i2v", use_meanflow=True)
mf.save_pretrained(os.path.join(out, "transformer_meanflow"), safe_serialization=True)

refs = {"x": torch.randn(1, 9, 3, 4, 6), "text": torch.randn(1, 10, 12), "text2": torch.randn(1, 6, 10),
        "image": torch.randn(1, 5, 6)}
m1 = torch.tensor([[1] * 7 + [0] * 3])
m2 = torch.tensor([[1] * 4 + [0] * 2])
z2 = torch.zeros(1, 6)
t = torch.tensor([700.0])
with torch.no_grad():
    refs["t2v"] = tr(refs["x"], t, refs["text"], m1, encoder_hidden_states_2=refs["text2"], encoder_attention_mask_2=m2,
                     image_embeds=torch.zeros(1, 5, 6), return_dict=False)[0]
    refs["i2v"] = tr(refs["x"], t, refs["text"], m1, encoder_hidden_states_2=torch.zeros(1, 6, 10),
                     encoder_attention_mask_2=z2, image_embeds=refs["image"], return_dict=False)[0]
    refs["meanflow"] = mf(refs["x"], t, refs["text"], m1, timestep_r=torch.tensor([400.0]),
                          encoder_hidden_states_2=torch.zeros(1, 6, 10), encoder_attention_mask_2=z2,
                          image_embeds=refs["image"], return_dict=False)[0]

vae = rand(AutoencoderKLHunyuanVideo15(latent_channels=4, block_out_channels=(8, 8, 16, 16, 16), layers_per_block=1), 0.15)
vae.save_pretrained(os.path.join(out, "vae"), safe_serialization=True)
refs["z"] = torch.randn(1, 4, 2, 6, 7)
refs["clip"] = torch.rand(1, 3, 5, 64, 96) * 2 - 1
refs["img"] = torch.rand(1, 3, 1, 128, 160) * 2 - 1
with torch.no_grad():
    refs["decoded"] = vae.decode(refs["z"]).sample
    refs["clip_mean"] = vae.encode(refs["clip"]).latent_dist.mode()
    refs["img_mean"] = vae.encode(refs["img"]).latent_dist.mode()
    vae.enable_tiling(tile_sample_min_height=64, tile_sample_min_width=64, tile_latent_min_height=4, tile_latent_min_width=4)
    refs["decoded_tiled"] = vae.decode(refs["z"]).sample
    refs["img_mean_tiled"] = vae.encode(refs["img"]).latent_dist.mode()
for k, v in refs.items():
    assert torch.isfinite(v).all(), k
save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))
print({k: tuple(v.shape) for k, v in refs.items()})

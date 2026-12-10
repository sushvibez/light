"""Tiny SDXL ControlNet with transformer_layers_per_block 0, the layout of
diffusers/controlnet-depth-sdxl-1.0-small: DownBlock2D only, and a mid block
whose Transformer2DModel keeps norm / proj_in / proj_out with no transformer
blocks. Writes models/testdata/controlnet-noattn-tiny/{config.json,
diffusion_pytorch_model.safetensors} and ref.safetensors: the inputs as
Light's SDControlNet.Forward takes them (sinusoidal timestep embedding, the
text_time addition embedding) and diffusers' residuals at scale 0.7.

Usage: python -I gen_controlnet_noattn_fixture.py <light repo root>
"""
import os
import sys

import torch
from diffusers import ControlNetModel
from safetensors.torch import save_file

out = os.path.join(sys.argv[1], "models", "testdata", "controlnet-noattn-tiny")
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
net = ControlNetModel(
    in_channels=4,
    down_block_types=("DownBlock2D", "DownBlock2D"),
    block_out_channels=(32, 32),
    layers_per_block=1,
    attention_head_dim=(2, 2),
    transformer_layers_per_block=(0, 0),
    cross_attention_dim=16,
    use_linear_projection=True,
    addition_embed_type="text_time",
    addition_time_embed_dim=8,
    projection_class_embeddings_input_dim=16 + 6 * 8,
    conditioning_embedding_out_channels=(16, 32),
).eval()
# Random weights everywhere (the zero convolutions would hide the trunk).
with torch.no_grad():
    for name, p in net.named_parameters():
        if p.ndim == 1 and name.endswith("weight"):
            p.copy_(1 + 0.1 * torch.randn_like(p))
        else:
            p.copy_(0.2 * torch.randn_like(p))
keys = set(net.state_dict())
assert not any("transformer_blocks" in k for k in keys), "expected no transformer blocks"
assert "mid_block.attentions.0.proj_in.weight" in keys
net.save_pretrained(out, safe_serialization=True)

B, h, w = 1, 8, 8
latent = torch.randn(B, 4, h, w)
cond = torch.rand(B, 3, 2 * h, 2 * w)
ctx = torch.randn(B, 5, 16)
text_embeds = torch.randn(B, 16)
time_ids = torch.tensor([[16.0, 16.0, 0.0, 0.0, 16.0, 16.0]])
t = torch.tensor([401])
with torch.no_grad():
    temb_in = net.time_proj(t).float()
    add_in = torch.cat([text_embeds, net.add_time_proj(time_ids.flatten()).reshape(B, -1)], dim=-1)
    down, mid = net(latent, t, encoder_hidden_states=ctx, controlnet_cond=cond, conditioning_scale=0.7,
                    added_cond_kwargs={"text_embeds": text_embeds, "time_ids": time_ids}, return_dict=False)
ref = {"latent": latent, "cond": cond, "ctx": ctx, "temb_in": temb_in, "add_in": add_in, "mid": mid}
for i, d in enumerate(down):
    ref[f"down.{i}"] = d
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
print(len(keys), "tensors;", len(down), "down residuals; mid", tuple(mid.shape), float(mid.abs().max()))

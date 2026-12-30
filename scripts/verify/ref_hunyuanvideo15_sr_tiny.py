#!/usr/bin/env python3
"""Tiny HunyuanVideo 1.5 super-resolution pieces for
models/hunyuanvideo15_sr_test.go and diffusion/hunyuanvideo15_sr_test.go,
F32 on the CPU.

    HV15_RELEASE=<checkout of github.com/Tencent-Hunyuan/HunyuanVideo-1.5> \
        python scripts/verify/ref_hunyuanvideo15_sr_tiny.py

The release's own SRTo720pUpsampler and SRTo1080pUpsampler (random
weights, saved with their names); a tiny diffusers
HunyuanVideo15Transformer3DModel with the super-resolution input (3C+2
channels, meanflow) saved in the release's layout (its names and config, as
tencent/HunyuanVideo-1.5 ships the SR transformers); and the release's SR
loop (hyvideo/pipelines/hunyuan_video_sr_pipeline.py: bilinear resize, the
upsampler, noise at strength 0.7, the low-resolution condition dropped below
t = 700, meanflow Euler on shift-2 sigmas) on given noise, for text to video
and image to video (a first-frame latent). Also the low- to high-resolution
bucket map for a few sizes.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, os.environ["HV15_RELEASE"])
from hyvideo.models.transformers.modules.upsample import SRTo720pUpsampler, SRTo1080pUpsampler  # noqa: E402
from hyvideo.utils.data_utils import generate_crop_size_list  # noqa: E402
from diffusers import HunyuanVideo15Transformer3DModel  # noqa: E402
from diffusers.models.transformers.transformer_hunyuan_video15 import HunyuanVideo15ByT5TextProjection  # noqa: E402

root = os.path.join(os.path.dirname(__file__), "..", "..")
mout = os.path.join(root, "models", "testdata", "hunyuanvideo15-sr-tiny")
dout = os.path.join(root, "diffusion", "testdata", "hunyuanvideo15-sr-tiny")
os.makedirs(mout, exist_ok=True)
os.makedirs(dout, exist_ok=True)
torch.manual_seed(0)


def rand(m, s=0.2):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * s)
    return m.float().eval()


def save_model(m, d, cfg):
    os.makedirs(d, exist_ok=True)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(d, "diffusion_pytorch_model.safetensors"))
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)


mref, dref = {}, {}
C = 4
# Upsamplers.
u720 = rand(SRTo720pUpsampler(in_channels=C, out_channels=C, hidden_channels=8, num_blocks=2), 0.15)
save_model(u720, os.path.join(mout, "up720"), {"_class_name": "SRTo720pUpsampler", "global_residual": False,
                                               "hidden_channels": 8, "in_channels": C, "num_blocks": 2, "out_channels": C})
u1080 = rand(SRTo1080pUpsampler(z_channels=C, out_channels=C, block_out_channels=(8, 16), num_res_blocks=2), 0.15)
save_model(u1080, os.path.join(mout, "up1080"), {"_class_name": "SRTo1080pUpsampler", "block_out_channels": [8, 16],
                                                 "is_residual": False, "num_res_blocks": 2, "out_channels": C, "z_channels": C})
x = torch.randn(1, C, 3, 5, 6)
with torch.no_grad():
    mref["up_in"], mref["up720_out"], mref["up1080_out"] = x, u720(x), u1080(x)

# The SR transformer: diffusers' model, saved under the release's names.
cfg = dict(in_channels=3 * C + 2, out_channels=C, num_attention_heads=2, attention_head_dim=8, num_layers=2,
           num_refiner_layers=2, mlp_ratio=2.0, text_embed_dim=12, text_embed_2_dim=10, image_embed_dim=6,
           rope_axes_dim=(2, 2, 4), use_meanflow=True, task_type="t2v", target_size=960)
tr = HunyuanVideo15Transformer3DModel(**cfg)
tr.context_embedder_2 = HunyuanVideo15ByT5TextProjection(10, 24, 16)
tr = rand(tr)
D = 16


def to_release(sd):
    """diffusers' names → the release's (the inverse of diffusers' conversion script)."""
    out = {}

    def mv(a, b):
        for s in (".weight", ".bias"):
            if a + s in sd:
                out[b + s] = sd.pop(a + s)

    mv("time_embed.timestep_embedder.linear_1", "time_in.mlp.0")
    mv("time_embed.timestep_embedder.linear_2", "time_in.mlp.2")
    mv("time_embed.timestep_embedder_r.linear_1", "time_r_in.mlp.0")
    mv("time_embed.timestep_embedder_r.linear_2", "time_r_in.mlp.2")
    mv("context_embedder.time_text_embed.timestep_embedder.linear_1", "txt_in.t_embedder.mlp.0")
    mv("context_embedder.time_text_embed.timestep_embedder.linear_2", "txt_in.t_embedder.mlp.2")
    mv("context_embedder.time_text_embed.text_embedder.linear_1", "txt_in.c_embedder.linear_1")
    mv("context_embedder.time_text_embed.text_embedder.linear_2", "txt_in.c_embedder.linear_2")
    mv("context_embedder.proj_in", "txt_in.input_embedder")
    for i in range(2):
        n, o = f"context_embedder.token_refiner.refiner_blocks.{i}.", f"txt_in.individual_token_refiner.blocks.{i}."
        mv(n + "norm1", o + "norm1")
        mv(n + "norm2", o + "norm2")
        for s in (".weight", ".bias"):
            out[o + "self_attn_qkv" + s] = torch.cat([sd.pop(n + "attn.to_" + q + s) for q in "qkv"], 0)
        mv(n + "attn.to_out.0", o + "self_attn_proj")
        mv(n + "ff.net.0.proj", o + "mlp.fc1")
        mv(n + "ff.net.2", o + "mlp.fc2")
        mv(n + "norm_out.linear", o + "adaLN_modulation.1")
    mv("context_embedder_2.norm", "byt5_in.layernorm")
    for j in (1, 2, 3):
        mv(f"context_embedder_2.linear_{j}", f"byt5_in.fc{j}")
    for a, b in (("norm_in", "0"), ("linear_1", "1"), ("linear_2", "3"), ("norm_out", "4")):
        mv("image_embedder." + a, "vision_in.proj." + b)
    mv("x_embedder.proj", "img_in.proj")
    mv("cond_type_embed", "cond_type_embedding")
    pairs = [("norm1.linear", "img_mod.linear"), ("norm1_context.linear", "txt_mod.linear"),
             ("attn.to_q", "img_attn_q"), ("attn.to_k", "img_attn_k"), ("attn.to_v", "img_attn_v"),
             ("attn.norm_q", "img_attn_q_norm"), ("attn.norm_k", "img_attn_k_norm"), ("attn.to_out.0", "img_attn_proj"),
             ("attn.add_q_proj", "txt_attn_q"), ("attn.add_k_proj", "txt_attn_k"), ("attn.add_v_proj", "txt_attn_v"),
             ("attn.norm_added_q", "txt_attn_q_norm"), ("attn.norm_added_k", "txt_attn_k_norm"),
             ("attn.to_add_out", "txt_attn_proj"), ("ff.net.0.proj", "img_mlp.fc1"), ("ff.net.2", "img_mlp.fc2"),
             ("ff_context.net.0.proj", "txt_mlp.fc1"), ("ff_context.net.2", "txt_mlp.fc2")]
    for i in range(2):
        for a, b in pairs:
            mv(f"transformer_blocks.{i}." + a, f"double_blocks.{i}." + b)
    for s in (".weight", ".bias"):
        scale, shift = sd.pop("norm_out.linear" + s).chunk(2, 0)
        out["final_layer.adaLN_modulation.1" + s] = torch.cat([shift, scale], 0)
    mv("proj_out", "final_layer.linear")
    assert not sd, sorted(sd)
    return out


rel = to_release({k: v.clone() for k, v in tr.state_dict().items()})
td = os.path.join(mout, "transformer")
os.makedirs(td, exist_ok=True)
save_file({k: v.contiguous() for k, v in rel.items()}, os.path.join(td, "diffusion_pytorch_model.safetensors"))
with open(os.path.join(td, "config.json"), "w") as f:
    json.dump({"_class_name": "HunyuanVideo_1_5_DiffusionTransformer", "concat_condition": False, "glyph_byT5_v2": True,
               "guidance_embed": False, "heads_num": 2, "hidden_size": D, "ideal_resolution": "720p", "ideal_task": None,
               "in_channels": 3 * C + 2, "is_reshape_temporal_channels": False, "mlp_act_type": "gelu_tanh",
               "mlp_width_ratio": 2, "mm_double_blocks_depth": 2, "mm_single_blocks_depth": 0, "out_channels": C,
               "patch_size": [1, 1, 1], "qk_norm": True, "qk_norm_type": "rms", "qkv_bias": True, "rope_dim_list": [2, 2, 4],
               "rope_theta": 256, "text_pool_type": None, "text_projection": "single_refiner", "text_states_dim": 12,
               "text_states_dim_2": None, "use_attention_mask": True, "use_cond_type_embedding": True, "use_meanflow": True,
               "vision_projection": "linear", "vision_states_dim": 6}, f, indent=1)

text, text2, image = torch.randn(1, 5, 12), torch.randn(1, 3, 10), torch.randn(1, 4, 6)
xin = torch.randn(1, 3 * C + 2, 2, 3, 4)


@torch.no_grad()
def fwd(x, t, r, img):
    return tr(hidden_states=x, image_embeds=img, timestep=torch.tensor([t]), timestep_r=torch.tensor([r]),
              encoder_hidden_states=text, encoder_attention_mask=torch.ones(1, 5), encoder_hidden_states_2=text2,
              encoder_attention_mask_2=torch.ones(1, 3), return_dict=False)[0]


mref.update(text=text, text2=text2, image=image, tr_in=xin, tr_t2v=fwd(xin, 700.0, 400.0, torch.zeros(1, 4, 6)),
            tr_i2v=fwd(xin, 300.0, 0.0, image))
save_file({k: v.contiguous() for k, v in mref.items()}, os.path.join(mout, "ref.safetensors"))

# The SR loop (the release's HunyuanVideo_1_5_SR_Pipeline.__call__, guidance 1).
T, h, w, H, W = 2, 3, 4, 5, 6
steps, shift, strength = 4, 2.0, 0.7
sig = torch.linspace(1, 0, steps + 1)
sig = shift * sig / (1 + (shift - 1) * sig)
ts = sig[:-1] * 1000
lq = torch.randn(1, C, T, h, w)
dref.update(lq=lq, text=text, text2=text2, image=image)


@torch.no_grad()
def sr(name, image_latent, img):
    noise, lq_noise = torch.randn(1, C, T, H, W), torch.randn(1, C, T, H, W)
    up = F.interpolate(lq.permute(0, 2, 1, 3, 4).reshape(T, C, h, w), size=(H, W), mode="bilinear", align_corners=False)
    up = u720(up.reshape(1, T, C, H, W).permute(0, 2, 1, 3, 4).float())
    lqn = (1 - strength) * up + strength * lq_noise
    cond, mask = torch.zeros(1, C, T, H, W), torch.zeros(1, 1, T, H, W)
    if image_latent is not None:
        cond[:, :, :1] = image_latent
        mask[:, :, 0] = 1
    full = torch.cat([cond, mask, lqn, torch.ones(1, 1, T, H, W)], 1)
    zero = full.clone()
    zero[:, C + 1:2 * C + 1] = 0
    zero[:, 2 * C + 1] = 0
    x = noise.clone()
    for i in range(steps):
        c = zero if ts[i] < 1000 * strength else full
        r = ts[i + 1] if i + 1 < steps else torch.tensor(0.0)
        v = fwd(torch.cat([x, c], 1), float(ts[i]), float(r), img)
        x = x + (sig[i + 1] - sig[i]) * v
        dref[f"{name}_step{i}"] = x.clone()
    dref.update({f"{name}_noise": noise, f"{name}_lq_noise": lq_noise, f"{name}_up": up, f"{name}_latents": x})


sr("t2v", None, torch.zeros(1, 4, 6))
il = torch.randn(1, C, 1, H, W)
dref["image_latent"] = il
sr("i2v", il, image)
save_file({k: v.contiguous() for k, v in dref.items()}, os.path.join(dout, "ref.safetensors"))


def bucket(lr_w, lr_h, base, size):
    lr = generate_crop_size_list(base_size=base, patch_size=16)
    hr = generate_crop_size_list(base_size=size, patch_size=16)
    ratios = np.array([float(a) / float(b) for a, b in hr])
    return [int(v) for v in hr[int(np.abs(ratios - float(lr_w) / float(lr_h)).argmin())]], [lr_w, lr_h] in [list(b) for b in lr]


buckets = []
for lw, lh, base, size in [(848, 480, 640, 960), (480, 848, 640, 960), (640, 640, 640, 960), (1280, 720, 960, 1440),
                           (720, 1280, 960, 1440), (1104, 832, 960, 1440)]:
    hr, ok = bucket(lw, lh, base, size)
    buckets.append({"lr": [lw, lh], "base": base, "size": size, "hr": hr, "lr_is_bucket": ok})
with open(os.path.join(dout, "ref.json"), "w") as f:
    json.dump({"steps": steps, "shift": shift, "strength": strength, "T": T, "h": h, "w": w, "H": H, "W": W,
               "buckets": buckets}, f, indent=1)
print("done", [b["hr"] for b in buckets])

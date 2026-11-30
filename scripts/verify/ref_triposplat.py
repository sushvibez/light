#!/usr/bin/env python3
"""Tiny TripoSplat references (VAST-AI-Research/TripoSplat's own model.py /
triposplat.py, CPU, F32) for models/triposplat_test.go and
diffusion/triposplat_test.go.

    python scripts/verify/ref_triposplat.py <TripoSplat checkout> <models/testdata> <diffusion/testdata>

Networks are built with upstream's classes at tiny sizes, seeded, rounded to
the released checkpoints' storage types (FP16 flow model and decoder, BF16
DINOv3, F32 FLUX.2 VAE), saved in the released files' layouts and key names,
reloaded through upstream's own loaders and run in F32. Records:

  models/testdata/triposplat-tiny/{flow,decoder}.safetensors and
  models/testdata/triposplat-tiny.json:
    sobol      the scrambled Sobol pos_pe (seed 123) at the real length 8192
    flow       one LatentSeqMMFlowModel forward
    sample     FlowEulerCfgSampler, 3 steps, guidance 3, shift 3
    octree     the octree decoder's logits and the anchors that
               OctreeProbabilityFixedlenDecoder.sample places with every
               torch.rand / rand_like fixed at 0.5
    gaussians  the Gaussian decoder's outputs, _build_gaussians' activated
               fields, the PLY rows of Gaussian.to_ply_bytes and the .splat
               bytes of to_splat_bytes
  diffusion/testdata/triposplat-pipe/{object.png,dinov3,vae}.safetensors and
  diffusion/testdata/triposplat-pipe.json:
    preprocess triposplat.preprocess_image of an RGBA object at a 64 px canvas
    condition  triposplat.encode_image (DINOv3 + FLUX.2 VAE tokens) with the
               VAE posterior noise recorded
"""
import base64, json, os, sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file, save_file

src, mdir, ddir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, src)
import model as M  # noqa: E402
import triposplat as T  # noqa: E402

r = lambda t: [round(float(v), 7) for v in np.asarray(torch.as_tensor(t).detach().double()).flatten()]
# Inputs are rounded as the JSON stores them, so both sides see the same values
# (the decoders' position embedding reaches ~3200 rad per unit).
q = lambda t: torch.tensor(r(t), dtype=torch.float32).view(t.shape)


def randomize(m, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "freqs" in name:
                p.copy_(torch.rand_like(p) * 4 + 0.5)
            elif "lambda1" in name or name.endswith(("ls1", "ls2")):
                p.copy_(0.5 + 0.2 * torch.randn_like(p))
            elif ("norm" in name and p.dim() == 1) or "gamma" in name:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.normal_(0, 0.08)
    return m.eval()


def save_as(sd, path, dt):
    save_file({k: (v.to(dt) if v.is_floating_point() else v).contiguous() for k, v in sd.items()}, path)


# --- flow model and decoders --------------------------------------------------

C = 128  # 2 heads of 64 (RePo's head dim is fixed at 64)
FLOW = dict(q_token_length=24, in_channels=16, cam_channels=5, out_channels=16, model_channels=C,
            cond_channels=32, cond2_channels=8, num_refiner_blocks=2, num_blocks=2, num_heads=2, mlp_ratio=2,
            qk_rms_norm=True, share_mod=True, use_shift_table=True)
OCT = dict(model_channels=C, cond_channels=16, num_blocks=2, num_heads=2, mlp_ratio=2, share_mod=True)
GS = dict(T.GS_DECODER_ARGS, model_channels=C, num_blocks=2, num_heads=2, mlp_ratio=2,
          representation_config=dict(T.GS_DECODER_ARGS["representation_config"], num_gaussians=4))

tiny = os.path.join(mdir, "triposplat-tiny")
os.makedirs(tiny, exist_ok=True)
flow = randomize(M.LatentSeqMMFlowModel(**FLOW), 1)
save_as(flow.state_dict(), os.path.join(tiny, "flow.safetensors"), torch.float16)
flow.load_safetensors(os.path.join(tiny, "flow.safetensors"))
flow = flow.float()
dec = M.OctreeGaussianDecoder(OCT, GS)
randomize(dec, 2)
save_as(dec.state_dict(), os.path.join(tiny, "decoder.safetensors"), torch.float16)
dec.load_safetensors(os.path.join(tiny, "decoder.safetensors"))
dec = dec.float().eval()

out = {}
sob = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=123).draw(8192)
idx = [0, 1, 2, 23, 1000, 4095, 4096, 8191]
out["sobol"] = {"n": 8192, "rows": idx, "values": r(sob[idx]), "sum": float(sob.double().sum())}

torch.manual_seed(10)
Lc = 7
lat, cam = q(torch.randn(1, 24, 16)), q(torch.randn(1, 1, 5))
f1, f2 = q(torch.randn(1, Lc, 32)), q(torch.randn(1, Lc, 8))
with torch.no_grad():
    v = flow({"latent": lat, "camera": cam}, torch.tensor([637.5]), {"feature1": f1, "feature2": f2})
out["flow"] = {"latent": r(lat), "camera": r(cam), "t": 637.5, "feature1": r(f1), "feature2": r(f2), "cond_len": Lc,
               "v_latent": r(v["latent"]), "v_camera": r(v["camera"])}

noise = {"latent": q(torch.randn(1, 24, 16)), "camera": q(torch.randn(1, 1, 5))}
rec = {k: r(v) for k, v in noise.items()}
with torch.no_grad():
    s = T.FlowEulerCfgSampler().sample(flow, {k: v.clone() for k, v in noise.items()},
                                       cond={"feature1": f1, "feature2": f2},
                                       neg_cond={"feature1": torch.zeros_like(f1), "feature2": torch.zeros_like(f2)},
                                       steps=3, shift=3.0, guidance_scale=3.0)
out["sample"] = {"noise_latent": rec["latent"], "noise_camera": rec["camera"], "steps": 3, "guidance": 3.0,
                 "shift": 3.0, "latent": r(s["latent"]), "camera": r(s["camera"])}

cond_lat = q(torch.randn(1, 24, 16))
cells = q(torch.rand(1, 5, 3))
with torch.no_grad():
    logits = dec.octree(cells, torch.tensor([16]), cond_lat)["logits"]
real_rand, real_rand_like = torch.rand, torch.rand_like
torch.rand = lambda *a, **k: torch.full(a if a and not isinstance(a[0], (tuple, list)) else a[0], 0.5,
                                        device=k.get("device"))
torch.rand_like = lambda x, **k: torch.full_like(x, 0.5, dtype=k.get("dtype", x.dtype))
with torch.no_grad():
    anchors = M.OctreeProbabilityFixedlenDecoder.sample(dec.octree, cond_lat, num_points=40, level=3)["points"]
torch.rand, torch.rand_like = real_rand, real_rand_like
out["octree"] = {"cond": r(cond_lat), "cells": r(cells), "res": 16, "logits": r(logits), "num_points": 40,
                 "level": 3, "anchors": r(anchors)}

pts = q(torch.rand(1, 6, 3))
with torch.no_grad():
    pred = dec.gs(x={"points": pts}, cond=cond_lat)
    g = T._build_gaussians(dec.gs, {"points": pts}, pred)[0]
rot = g._rotation + g.rots_bias[None, :]
ply = g.to_ply_bytes()
body = ply[ply.index(b"end_header\n") + len(b"end_header\n"):]
out["gaussians"] = {"points": r(pts), "features": r(pred["features"]), "xyz": r(g.get_xyz),
                    "features_dc": r(g._features_dc), "scaling": r(g.get_scaling),
                    "rotation": r(rot / rot.norm(dim=-1, keepdim=True)), "opacity": r(g.get_opacity),
                    "ply_rows": r(np.frombuffer(body, dtype="<f4").copy()),
                    "splat": base64.b64encode(g.to_splat_bytes()).decode()}
json.dump(out, open(os.path.join(mdir, "triposplat-tiny.json"), "w"))
print("flow", tuple(v["latent"].shape), "anchors", tuple(anchors.shape), "gaussians", tuple(g.get_xyz.shape))

# --- preprocessing and image conditioning -------------------------------------

S = 64
pipe = os.path.join(ddir, "triposplat-pipe")
os.makedirs(pipe, exist_ok=True)
H, W = 80, 96  # an off-centre soft ellipse with a colour ramp (the short side is resized to S)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
d = ((xx - 58) / 22) ** 2 + ((yy - 34) / 15) ** 2
rgba = np.zeros((H, W, 4), np.uint8)
rgba[..., 0] = (xx / W * 255).astype(np.uint8)
rgba[..., 1] = (yy / H * 255).astype(np.uint8)
rgba[..., 2] = 180
rgba[..., 3] = (np.clip((1.15 - d) * 4, 0, 1) * 255).round().astype(np.uint8)
Image.fromarray(rgba, "RGBA").save(os.path.join(pipe, "object.png"))
T._CANVAS_SIZE = S
prepared = T.preprocess_image(Image.open(os.path.join(pipe, "object.png")), rmbg=None)

torch.manual_seed(31)
dino = randomize(M.DinoV3ViT(hidden_size=64, num_heads=2, num_layers=2, intermediate_size=96), 31)
hf = {}
for k, v in dino.state_dict().items():  # upstream's names -> the released (transformers) ones
    k = (k.replace("patch_embed.proj.", "embeddings.patch_embeddings.")
         .replace("cls_token", "embeddings.cls_token").replace("register_tokens", "embeddings.register_tokens"))
    if k.startswith("blocks."):
        _, i, rest = k.split(".", 2)
        rest = rest.replace("attn.", "attention.").replace("ls1", "layer_scale1.lambda1").replace("ls2", "layer_scale2.lambda1")
        k = f"layer.{i}.{rest}"
    hf[k] = v
hf["embeddings.mask_token"] = torch.zeros(1, 1, 64)
save_as(hf, os.path.join(pipe, "dinov3.safetensors"), torch.bfloat16)
dino.load_safetensors(os.path.join(pipe, "dinov3.safetensors"))
dino = dino.float()


class TinyFlux2Encoder(M.Flux2Encoder):
    """Flux2Encoder with block channels (32, 64, 64, 64); same forward."""

    def __init__(self, ch=(32, 64, 64, 64)):
        nn.Module.__init__(self)
        R = M.Flux2ResnetBlock
        self.conv_in = nn.Conv2d(3, ch[0], 3, 1, 1)
        prev = ch[0]
        for i, c in enumerate(ch):
            setattr(self, f"down_{i}_resnets", nn.ModuleList([R(prev, c, use_shortcut=prev != c), R(c, c)]))
            if i < 3:
                setattr(self, f"down_{i}_sampler", M.Flux2Downsampler(c))
            prev = c
        self.mid_attn = M.Flux2Attention(prev)
        self.mid_resnets = nn.ModuleList([R(prev, prev), R(prev, prev)])
        self.conv_norm_out = nn.GroupNorm(32, prev, eps=1e-6)
        self.conv_out = nn.Conv2d(prev, 64, 3, 1, 1)


vae = M.Flux2VAEEncoder()
vae.encoder = TinyFlux2Encoder()
randomize(vae, 32)
with torch.no_grad():
    vae.bn.running_mean.copy_(0.1 * torch.randn(128))
    vae.bn.running_var.copy_(1 + 0.3 * torch.rand(128))
sd = {}
for k, v in vae.state_dict().items():  # upstream's flattened names -> diffusers'
    if k.startswith("encoder.down_"):
        i, tail = k[len("encoder.down_"):].split("_", 1)
        kind, rest = tail.split(".", 1)
        k = (f"encoder.down_blocks.{i}.resnets.{rest}" if kind == "resnets"
             else f"encoder.down_blocks.{i}.downsamplers.0.{rest}")
    elif k.startswith("encoder.mid_resnets."):
        k = "encoder.mid_block.resnets." + k[len("encoder.mid_resnets."):]
    elif k.startswith("encoder.mid_attn."):
        k = "encoder.mid_block.attentions.0." + k[len("encoder.mid_attn."):]
    sd[k] = v
save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(pipe, "vae.safetensors"))
vae.load_safetensors(os.path.join(pipe, "vae.safetensors"))
vae = vae.eval()

with torch.no_grad():
    cond = T.encode_image(prepared, dino, vae, generator=torch.Generator().manual_seed(7))
    eps = torch.randn(1, 32, S // 8, S // 8, generator=torch.Generator().manual_seed(7))
pixels = T.transforms.ToTensor()(prepared)
json.dump({"size": S, "pixels": r(pixels), "eps": r(eps), "feature1": r(cond["feature1"]),
           "feature2": r(cond["feature2"])}, open(os.path.join(ddir, "triposplat-pipe.json"), "w"))
print("pixels", tuple(pixels.shape), "f1", tuple(cond["feature1"].shape), "f2", tuple(cond["feature2"].shape))

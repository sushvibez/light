"""Tiny FLiTo fixture from the release's own PyTorch classes.

usage: python ref_flito.py <ml-flito checkout> <out dir>

Builds a seeded, tiny dit_imf.MultiHeadFullSelfDiffusionTransformer (the
generator, with the time-start, time-end and time-delta tokens flito_1step
uses) and a tiny DINOv2 with registers, then writes:

  dino/                 config.json + model.safetensors for LoadDINOv2
  flito.safetensors     the generator under velocity_estimator_ema.module.
                        and the patch encoder's projection and paddings
  case.safetensors      inputs and outputs: rgb, alpha, cond (the encoder's
                        tokens), x, call (one forward, t 0 -> 1), sample2
                        (two Euler steps, unnormalised)

The encoder side mirrors SpatialDinov2 for "dinov2_vitl14_reg_rgba_4_11_17_23"
on transformers' Dinov2WithRegistersModel (torch.hub's model is not
available offline): blocks 4, 11, 17 and 23, the CLS, register and patch
tokens concatenated over blocks and layer-normalised, beside the 14x14
projection of [normalised premultiplied RGB, alpha] with learned paddings
for the CLS and register rows.

Only torch, transformers and safetensors are needed: timm's Mlp, the config
helpers and plibs are replaced by small stand-ins.
"""

import json
import os
import sys
import types

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

src, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(src, "src"))


def shim():
    class Mlp(torch.nn.Module):
        def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=torch.nn.GELU, drop=0.0, bias=True, **kw):
            super().__init__()
            hidden_features = hidden_features or in_features
            out_features = out_features or in_features
            self.fc1 = torch.nn.Linear(in_features, hidden_features, bias=bias)
            self.act = act_layer()
            self.fc2 = torch.nn.Linear(hidden_features, out_features, bias=bias)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class DropPath(torch.nn.Identity):
        def __init__(self, *a, **k):
            super().__init__()

    timm = types.ModuleType("timm")
    tm = types.ModuleType("timm.models")
    vt = types.ModuleType("timm.models.vision_transformer")
    vt.Mlp, vt.DropPath = Mlp, DropPath
    sys.modules.update({"timm": timm, "timm.models": tm, "timm.models.vision_transformer": vt})
    su = types.ModuleType("lito.script_utils")
    cu = types.ModuleType("lito.script_utils.config_utils")
    cu.instantiate_from_config = lambda *a, **k: None
    su.config_utils = cu
    sys.modules.update({"lito.script_utils": su, "lito.script_utils.config_utils": cu})
    pl = types.ModuleType("plibs")
    pp = types.ModuleType("plibs.ppoint")
    pp.PackedPoint = object
    pl.ppoint = pp
    pu = types.ModuleType("plibs.utils")
    pl.utils = pu
    sys.modules.update({"plibs": pl, "plibs.ppoint": pp, "plibs.utils": pu})


from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel  # noqa: E402  (before the timm stand-in)

shim()
from lito.models import dit_imf  # noqa: E402
from lito.models.layers import FinalLayer  # noqa: E402
from lito.models.vector_decoder import VectorDecoder  # noqa: E402

torch.manual_seed(0)
os.makedirs(os.path.join(out, "dino"), exist_ok=True)

# --- encoder: tiny DINOv2 with registers (24 blocks so 4/11/17/23 exist) ---
D, P, H, W, NREG, PROJ = 8, 14, 42, 42, 4, 8  # the position table's own size, as FLiTo's 518 is
dcfg = Dinov2WithRegistersConfig(hidden_size=D, num_hidden_layers=24, num_attention_heads=2, intermediate_size=16,
                                 patch_size=P, image_size=H, num_register_tokens=NREG, layerscale_value=1.0)
dino = Dinov2WithRegistersModel(dcfg).eval()
with torch.no_grad():
    for p in dino.parameters():
        p.copy_(torch.randn_like(p) * 0.3)
dino.save_pretrained(os.path.join(out, "dino"), safe_serialization=True)

proj = torch.nn.Conv2d(4, PROJ, kernel_size=P, stride=P)
pad = torch.nn.Parameter(torch.randn(1 + NREG, PROJ) * 0.5)
with torch.no_grad():
    proj.weight.copy_(torch.randn_like(proj.weight) * 0.1)
    proj.bias.copy_(torch.randn_like(proj.bias) * 0.1)

rgb = torch.rand(1, 3, H, W)
alpha = (torch.rand(1, 1, H, W) > 0.3).float()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
with torch.no_grad():
    norm = (rgb * alpha - mean) / std
    hs = dino(pixel_values=norm, output_hidden_states=True).hidden_states
    feat = torch.cat([hs[i + 1] for i in (4, 11, 17, 23)], dim=-1)  # block i's output
    feat = F.layer_norm(feat, feat.shape[-1:])
    lp = proj(torch.cat([norm, alpha], dim=1))  # (1, PROJ, ph, pw)
    lp = lp.reshape(1, PROJ, -1).permute(0, 2, 1)
    lp = torch.cat([pad.unsqueeze(0), lp], dim=1)
    cond = torch.cat([feat, lp], dim=-1)

# --- generator ---
NL, DL, DH, NH, NB, NT = 16, 8, 32, 4, 2, 2
gen = dit_imf.MultiHeadFullSelfDiffusionTransformer(
    num_latent=NL, dim_latent=DL, dim_cond_token=cond.shape[-1],
    num_time_start_tokens=NT, num_time_end_tokens=NT, num_time_delta_tokens=NT,
    num_shared_blocks=NB, dim_hidden=DH, num_self_heads=NH,
    use_rmsnorm=True, use_swiglu=True, mlp_ratio=3, norm_type="rmsnorm",
).eval()
with torch.no_grad():
    for n, p in gen.named_parameters():
        p.copy_(torch.randn_like(p) * (0.5 if ("scale" in n or "pos_mtx" in n) else 0.2))
        if n.endswith(".scale"):
            p.add_(1.0)


def call(x, t0, t1):
    o = gen(tokens=x, t_start=torch.tensor([t0]), t_end=torch.tensor([t1]), cond=cond)
    return o[0] if isinstance(o, (list, tuple)) else o


x = torch.randn(1, NL, DL)
MEAN, STD = 0.0661, 1.6464
with torch.no_grad():
    c1 = call(x, 0.0, 1.0)
    y = x.clone()
    ts = torch.linspace(0, 1, 3)
    for i in range(2):
        y = y + (ts[i + 1] - ts[i]) * call(y, float(ts[i]), float(ts[i + 1]))
    s2 = y * STD + MEAN

# --- voxel decoder: point_decoder.SSLatentDecoder's parts (input linear,
# VectorDecoder with "learned_randn+poszyx" queries, FinalLayer, permute) ---
VR, VD, VQKV, VH, VB, VS, VSS = 4, 16, 32, 2, 2, 2, 4
vin = torch.nn.Linear(DL, VD)
vnet = VectorDecoder(dim_input_token=VD, init_query_q=VR, init_query_h=VR, init_query_w=VR, init_method="learned_randn+poszyx",
                     dim_output=VD, dim_perceiver=VD, perceiver_num_blocks=VB, perceiver_dim_qkv=VQKV,
                     perceiver_num_self_attn=VS, perceiver_num_self_heads=VH, perceiver_num_cross_heads=VH,
                     perceiver_dropout_prob=0.0, perceiver_use_rmsnorm=True, perceiver_mlp_ratio=2,
                     perceiver_add_write_back=False, upsample_num_blocks=0, upsample_kernel_size=1).eval()
vfin = FinalLayer(dim_input=VD, dim_output=VSS, dim_cond_feature=0)
vox = torch.nn.ModuleDict({"input_linear": vin, "net": vnet, "final_layer": vfin}).eval()
with torch.no_grad():
    for n, p in vox.named_parameters():
        p.copy_(torch.randn_like(p) * 0.3)
        if n.endswith(".scale") or (n.endswith(".weight") and p.ndim == 1):
            p.add_(1.0)
    vo = vfin(vnet(input_tokens=vin(s2)))  # (1, q, h, w, dss)
    ss = vo.permute(0, 4, 1, 2, 3).contiguous()

sd = {"velocity_estimator_ema.module." + k: v.contiguous() for k, v in gen.state_dict().items()}
sd.update({"pretrained_tokenizer.voxel_decoder." + k: v.contiguous() for k, v in vox.state_dict().items()})
sd["patch_encoder.learnable_model.weight"] = proj.weight.detach().contiguous()
sd["patch_encoder.learnable_model.bias"] = proj.bias.detach().contiguous()
sd["patch_encoder.learnable_paddings"] = pad.detach().contiguous()
save_file(sd, os.path.join(out, "flito.safetensors"))
save_file({"rgb": rgb, "alpha": alpha, "cond": cond.contiguous(), "x": x, "call": c1.contiguous(), "sample2": s2.contiguous(), "ss_latent": ss},
          os.path.join(out, "case.safetensors"))
json.dump({"num_latent": NL, "dim_latent": DL, "dim_hidden": DH, "num_heads": NH, "blocks": NB, "time_tokens": NT,
           "dim_cond": cond.shape[-1], "latent_mean": MEAN, "latent_std": STD,
           "voxel_blocks": VB, "voxel_self": VS, "voxel_heads": VH},
          open(os.path.join(out, "case.json"), "w"))
print("cond", tuple(cond.shape), "call", tuple(c1.shape), float(c1.abs().mean()), "sample2", float(s2.abs().mean()))

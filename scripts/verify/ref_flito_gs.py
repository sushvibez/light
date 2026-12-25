"""Tiny FLiTo Gaussian-decoder fixture from the release's own PyTorch code.

usage: python ref_flito_gs.py <ml-flito checkout> <out dir>

Runs lito.models.spoint_encoder.SPointPerceiverEncoder (global cross
attention, self attention within voxel windows, with plibs.ppoint's own
window grouping and its pytorch attention path) inside the rest of
point_decoder.GaussianDecoderXv as FLiTo configures it: the Fourier encoding
of each voxel centre, point_linear and point_mlp, and the shape and colour
output MLPs (get_output_mlp: LayerNorm, layers.SwiGLU, FinalLayer), then
decode_gs's activations.

Writes gs.safetensors (weights under pretrained_tokenizer.gs_decoder.) and
gs_case.safetensors (pts, tokens, the Gaussians) beside gs_case.json.

pytorch3d (used only by k-NN paths), timm's Mlp, the config helpers and
point_encoder are replaced by small stand-ins; the rest is the release's,
except that the global cross attention runs in F32 (ppoint's pytorch path
casts F32 inputs to BF16, see cross_f32).
"""

import json
import os
import sys
import types

import torch
from safetensors.torch import save_file

src, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(src, "src"))
sys.path.insert(0, os.path.join(src, "libraries", "plibs", "src"))


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class Mlp(torch.nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=torch.nn.GELU, drop=0.0, bias=True, **kw):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_features, hidden_features or in_features, bias=bias)
        self.act = act_layer()
        self.fc2 = torch.nn.Linear(hidden_features or in_features, out_features or in_features, bias=bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class DropPath(torch.nn.Identity):
    def __init__(self, *a, **k):
        super().__init__()


stub("timm")
stub("timm.models")
stub("timm.models.vision_transformer", Mlp=Mlp, DropPath=DropPath)
p3 = stub("pytorch3d")
p3.ops = stub("pytorch3d.ops")
su = stub("lito.script_utils")
su.config_utils = stub("lito.script_utils.config_utils", instantiate_from_config=lambda *a, **k: None)
stub("lito.models.point_encoder", ShapeLatent=object)

from lito.models.layers import FinalLayer, FourierEmbed, SwiGLU  # noqa: E402
from lito.models.spoint_encoder import SPointPerceiverEncoder  # noqa: E402
from plibs import ppoint  # noqa: E402
from plibs.ppoint import PackedPoint  # noqa: E402


def cross_f32(packed_query_coord, packed_query, packed_kv_coord, packed_key, packed_value, **kw):
    """ppoint.cross_softmax_attention_with_packed_qkv_pytorch's equal-length branch without its BF16 cast
    (it casts F32 q, k and v to BF16 to mimic xformers), so the tiny check compares F32 with F32."""
    assert len(packed_query_coord.seq_lens) == 1
    q, k, v = (t.unsqueeze(0).permute(0, 2, 1, 3) for t in (packed_query, packed_key, packed_value))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3)[0]


ppoint.cross_softmax_attention_with_packed_qkv_pytorch = cross_f32

torch.manual_seed(0)
os.makedirs(out, exist_ok=True)

D, DL, NB, NS, H, K, SH, NF, NL = 32, 8, 2, 2, 4, 4, 3, 4, 16
NSH = (SH + 1) ** 2


def out_mlp(dout):
    return torch.nn.Sequential(torch.nn.LayerNorm(D, eps=1e-6), SwiGLU(D, D, D, bias=False), FinalLayer(dim_input=D, dim_output=dout))


m = torch.nn.ModuleDict({
    "xyz_encoding": FourierEmbed(dim_pos=3, include_input=False, min_freq_log2=0, max_freq_log2=12, num_freqs=NF, log_sampling=True),
    "point_linear": torch.nn.Linear(3 + 6 * NF, D),
    "point_mlp": out_mlp(D),
    "perceiver": SPointPerceiverEncoder(dim_latent=D, dim_token=DL, num_blocks=NB, dim_qkv=D, cross_attn_type="global",
                                        self_attn_type="localized_voxel", self_cell_widths=0.25, num_self_attn=NS,
                                        num_self_heads=H, num_cross_heads=H, mlp_ratio=4, mlp_type="swiglu",
                                        linear_in_attn_add_bias=True, mlp_add_bias=False, add_kv_linear=True),
    "gs_output_shape_mlp": out_mlp(K * 10),
    "gs_output_color_mlp": out_mlp(K * (1 + 3 * NSH)),
}).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        p.copy_(torch.randn_like(p) * 0.3)
        if n.endswith(".scale") or (n.endswith(".weight") and p.ndim == 1):
            p.add_(1.0)

# voxel centres of a 64^3 grid in [-1, 1], spread over several 0.25 windows
# (both unshifted and shifted), plus the latent tokens
G = 64
cells = torch.randint(0, 24, (40, 3)) + 20
cells = torch.unique(cells, dim=0)
pts = (cells.float() + 0.5) * (2.0 / G) - 1
tok = torch.randn(1, NL, DL) * 2

with torch.no_grad():
    q = torch.cat([pts, m["xyz_encoding"](pts)], dim=-1)
    q = m["point_mlp"](m["point_linear"](q))
    lat_coord = PackedPoint(coord=torch.zeros(NL, 3), seq_lens=[NL])
    reg = PackedPoint(coord=pts, seq_lens=[pts.shape[0]])
    x = m["perceiver"](input_tokens=tok[0], latent_tokens=q, coord_input_tokens=lat_coord, coord_latents=reg,
                       attn_backend="pytorch")
    s = m["gs_output_shape_mlp"](x).reshape(-1, K, 10)
    c = m["gs_output_color_mlp"](x).reshape(-1, K, 1 + 3 * NSH)
    xyz = (s[..., 0:3].sigmoid() * 2 - 1) * 0.05 + pts.unsqueeze(-2)
    rot = torch.nn.functional.normalize(s[..., 3:7], dim=-1)
    sc = s[..., 7:10].sigmoid() * 0.01
    sc = (sc**2 + 0.001**2).sqrt()
    op = (1.0 * c[..., 0:1] + 0.1).sigmoid()
    sh = c[..., 1:].reshape(-1, K, NSH, 3)

sd = {"pretrained_tokenizer.gs_decoder." + k: v.contiguous() for k, v in m.state_dict().items()}
save_file(sd, os.path.join(out, "gs.safetensors"))
save_file({"pts": pts.contiguous(), "tokens": tok.contiguous(), "query": q.contiguous(), "perceived": x.contiguous(), "xyz": xyz.contiguous(), "rotation": rot.contiguous(),
           "scaling": sc.contiguous(), "opacity": op.contiguous(), "sh": sh.contiguous()},
          os.path.join(out, "gs_case.safetensors"))
json.dump({"blocks": NB, "self": NS, "heads": H, "expansion": K, "sh_degree": SH}, open(os.path.join(out, "gs_case.json"), "w"))
print("points", pts.shape[0], "gaussians", xyz.shape[0] * K, float(xyz.abs().mean()), float(sh.abs().mean()))

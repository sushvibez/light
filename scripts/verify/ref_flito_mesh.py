"""Tiny FLiTo mesh-decoder fixture from the release's own PyTorch code.

usage: python ref_flito_mesh.py <ml-flito checkout> <flexicubes dir> <out dir>

Builds lito.models.point_decoder.MeshDecoder_v2 with sparse_impl="lito" (the
sparse head without spconv that the release's demo runs off CUDA:
sparse_mesh_head's subdivide blocks, its gather submanifold convolutions and
spconv's 1x1x1 weight reading) at a small size, and runs the demo's SDF-mesh
chain on it (lito.models.sdf_mesh): network_features in F32, extract_mesh
(the box extraction, cube2mesh_box) and, as a check, the dense
SparseFeatures2Mesh; then the vertex colours from Gaussians (gaussian_colours,
bake_vertex_rgb).

<flexicubes dir> holds trellis/representations/mesh/flexicubes/{flexicubes,
tables}.py (TRELLIS's FlexiCubes submodule, MaxtirError/FlexiCubes@815e075),
which the release's cube2mesh imports as trellis.representations.mesh.
flexicubes. TRELLIS's other modules are not needed for sparse_impl "lito";
`trellis` is a stub package, kaolin's check_tensor a no-op.

Stand-ins as in ref_flito_gs.py (timm's Mlp, pytorch3d, the config helpers,
point_encoder), plus plibs.utils (not used by the mesh path) and
scipy.spatial.cKDTree (an exact brute-force k-NN); the global cross
attention runs in F32 (ppoint's pytorch path casts F32 to BF16).

Writes mesh.safetensors (weights under pretrained_tokenizer.mesh_decoder.),
mesh_case.safetensors and mesh_case.json.
"""

import json
import os
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file

src, fc_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(src, "src"))
sys.path.insert(0, os.path.join(src, "libraries", "plibs", "src"))


def stub(name, path=None, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    if path is not None:
        m.__path__ = [path]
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


class BruteKDTree:
    """scipy.spatial.cKDTree's query(points, k) by exact brute force (float64)."""

    def __init__(self, data):
        self.data = torch.as_tensor(np.asarray(data, dtype=np.float64))

    def query(self, x, k, workers=-1):
        d = torch.cdist(torch.as_tensor(np.asarray(x, dtype=np.float64)), self.data)
        dist, idx = d.topk(k, dim=1, largest=False, sorted=True)
        return dist.numpy(), idx.numpy()


stub("timm")
stub("timm.models")
stub("timm.models.vision_transformer", Mlp=Mlp, DropPath=DropPath)
p3 = stub("pytorch3d")
p3.ops = stub("pytorch3d.ops")
su = stub("lito.script_utils")
su.config_utils = stub("lito.script_utils.config_utils", instantiate_from_config=lambda *a, **k: None)
stub("lito.models.point_encoder", ShapeLatent=object)
stub("plibs.utils")
stub("scipy")
stub("scipy.spatial", cKDTree=BruteKDTree)
# lito.integrations.trellis without its __init__ (which puts a TRELLIS checkout on sys.path)
import lito.integrations  # noqa: E402  (a namespace package)

lito.integrations.trellis = stub("lito.integrations.trellis", os.path.join(src, "src", "lito", "integrations", "trellis"))
stub("trellis", os.path.join(fc_dir, "trellis"))
stub("trellis.modules", os.path.join(fc_dir, "trellis", "modules"))
stub("trellis.modules.sparse", SparseTensor=object)
stub("trellis.representations", os.path.join(fc_dir, "trellis", "representations"))
stub("trellis.representations.mesh", os.path.join(fc_dir, "trellis", "representations", "mesh"))
stub("kaolin")
stub("kaolin.utils")
stub("kaolin.utils.testing", check_tensor=lambda *a, **k: True)

from lito.models import point_decoder, sdf_mesh, sparse_mesh_head  # noqa: E402
from plibs import ppoint  # noqa: E402


def cross_f32(packed_query_coord, packed_query, packed_kv_coord, packed_key, packed_value, **kw):
    """ppoint.cross_softmax_attention_with_packed_qkv_pytorch's equal-length branch without its BF16 cast."""
    assert len(packed_query_coord.seq_lens) == 1
    q, k, v = (t.unsqueeze(0).permute(0, 2, 1, 3) for t in (packed_query, packed_key, packed_value))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3)[0]


ppoint.cross_softmax_attention_with_packed_qkv_pytorch = cross_f32

torch.manual_seed(0)
os.makedirs(out, exist_ok=True)

# The real decoder: dim_latent 32, grid 64, perceiver 512, 6 blocks, 16 heads, 32 Fourier bands.
DL, G, D, NB, NS, H, NF, NL, NG32 = 8, 16, 32, 2, 2, 4, 4, 16, 4
# The subdivide blocks' GroupNorms have 32 groups, which needs perceiver_dim >= 256; the tiny head is the release's
# own SubdivideBlock3d with 4 groups instead (Light reads the group count as a parameter).
Subdivide = sparse_mesh_head.SubdivideBlock3d
sparse_mesh_head.SubdivideBlock3d = lambda *a, **k: Subdivide(*a, num_groups=NG32, **k)
m = point_decoder.MeshDecoder_v2(
    dim_latent=DL, grid_size=G, model_vertex_normal=True, num_given_mlp_layers=1, perceiver_dim=D,
    perceiver_num_blocks=NB, perceiver_num_self_attn=NS, perceiver_self_attn_type="localized_voxel", num_heads=H,
    mlp_type="swiglu", linear_in_attn_add_bias=True, mlp_add_bias=True, pos_enc_name_xyz="fourier",
    pos_enc_config=dict(dim_pos=3, include_input=True, min_freq_log2=0, max_freq_log2=12, num_freqs=NF, log_sampling=True),
    sparse_impl="lito", conv_backend="torch",
)
sparse_mesh_head.SubdivideBlock3d = Subdivide
m = m.eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if p.ndim == 1:
            p.copy_(torch.randn_like(p) * 0.3)
            if n.endswith(".scale") or n.endswith(".weight"):
                p.add_(1.0)
        else:
            fan_in = p[0].numel()
            p.copy_(torch.randn_like(p) * (1.5 / fan_in**0.5))
    # outputs of order 1 (the real decoder's range), so FlexiCubes' gamma sigmoids do not saturate: at 1 - 1e-7 a
    # last-bit difference between two exp implementations decides a quad's diagonal
    m.out_layer.weight.mul_(0.05)
    m.out_layer.bias.mul_(0.05)

# occupied cells: a ball of the 16^3 grid (lexicographic, as sdf_mesh.estimate_cells lists them)
ii = torch.stack(torch.meshgrid(*[torch.arange(G)] * 3, indexing="ij"), dim=-1).reshape(-1, 3)
centre = (ii.float() + 0.5) * (2.0 / G) - 1
ijk = ii[(centre - torch.tensor([0.05, -0.1, 0.0])).norm(dim=-1) < 0.24]
tok = torch.randn(1, NL, DL) * 2

cap = {}


def hook(name):
    def f(mod, inp, outp):
        cap[name] = (outp.feats if hasattr(outp, "feats") else outp).detach().clone()
        if hasattr(outp, "coords"):
            cap[name + "_coords"] = outp.coords.detach().clone()
    return f


m.point_mlp.register_forward_hook(hook("query"))
m.perceiver.register_forward_hook(hook("perceived"))
m.upsample[0].register_forward_hook(hook("up1"))
m.upsample[1].register_forward_hook(hook("up2"))

with torch.no_grad():
    feats = sdf_mesh.network_features(mesh_decoder=m, fpoint_latent=tok, ijk=ijk, attn_backend="pytorch", autocast_dtype=None)
    box = sdf_mesh.extract_mesh(mesh_decoder=m, features=feats, crop=True, device="cpu")
    dense = sdf_mesh.extract_mesh(mesh_decoder=m, features=feats, crop=False)
assert torch.equal(box["faces"], dense["faces"]) and torch.equal(box["vertices"], dense["vertices"]), "box != dense"
verts, faces = box["vertices"].float(), box["faces"].long()

# vertex colours from Gaussians near the surface (degree-3 SH) and normals
NG = 200
gxyz = verts[torch.randint(0, len(verts), (NG,))] + torch.randn(NG, 3) * 0.02
gsh = torch.randn(NG, 16, 3) * 0.8
gop = torch.rand(NG, 1)
gc = sdf_mesh.gaussian_colours(dict(xyz_w=gxyz, rgb_sh=gsh, opacity=gop))
rgb = sdf_mesh.bake_vertex_rgb(vertex_xyz_w=verts.numpy(), gaussians=gc)

sd = {"pretrained_tokenizer.mesh_decoder." + k: v.contiguous() for k, v in m.state_dict().items()}
save_file(sd, os.path.join(out, "mesh.safetensors"))
save_file({
    "tokens": tok.contiguous(), "cells": ijk.int().contiguous(), "query": cap["query"].contiguous(),
    "perceived": cap["perceived"].contiguous(), "up1": cap["up1"].contiguous(), "up2": cap["up2"].contiguous(),
    "fine_coords": cap["up2_coords"][:, 1:].int().contiguous(), "feats": feats.feats.contiguous(),
    "vertices": verts.contiguous(), "faces": faces.int().contiguous(),
    "g_xyz": gxyz.contiguous(), "g_sh": gsh.contiguous(), "g_opacity": gop.contiguous(),
    "rgb": torch.from_numpy(rgb).contiguous(),
}, os.path.join(out, "mesh_case.safetensors"))
json.dump({"grid": G, "blocks": NB, "self": NS, "heads": H, "groups": NG32}, open(os.path.join(out, "mesh_case.json"), "w"))
print("cells", len(ijk), "cubes", feats.feats.shape[0], "vertices", len(verts), "faces", len(faces),
      float(feats.feats.abs().mean()), float(rgb.mean()))

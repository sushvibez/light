#!/usr/bin/env python3
"""Tiny AniGen SLat decoder references (VAST-AI-Research/AniGen's own
modules, CPU, F32) for models/anigen_dec_test.go.

    python -I scripts/verify/ref_anigen_dec.py <AniGen checkout> <models/testdata>

Builds a seeded tiny AniGenElasticSLatMeshDecoder in the release layout
(anigen-tiny/slat_dae/config.json {"models": {"decoder": ...}} +
ckpts/decoder_final.pt) with the released options otherwise: three swin
torsos (shape 64 ch / 4 heads, skeleton and skin 32 / 2, window 4, the
skin / skeleton blocks without contexts), two SparseSubdivideBlock3d per
mesh and skin branch, the skeleton heads on the voxel centres (joint and
parent offsets, their confidences, 4 skin features), FlexiCubes with colour
and per-vertex skin features at 4x the latent resolution, mean-shift joint
grouping, and the "tree" TreeTransformerSkinDecoder (16 channels, 2
blocks, no vertex cross attention). The only change: SparseSubdivideBlock3d
uses 4 GroupNorm groups instead of 32 (32 would need 256 channels), which
the config records as "num_groups" for Light.

pytorch3d is replaced by plain-PyTorch knn_points (squared distances,
ascending) and ball_query (the first K points of p2 in index order with
squared distance < r², the rest -1 / 0), as pytorch3d computes them; the
sparse backends are trellis_backends.py's stand-ins (+ kaolin's
check_tensor).

Writes anigen-dec.safetensors with:
  coords, coords_skl, x, x_skl      the latents (resolution 8)
  feats                             out_layer ‖ out_layer_skin per fine cube (64 N, 101 + 32)
  fine                              the fine cubes' coords (SparseSubdivide order)
  skl                               out_layer_skl ‖ out_layer_skl_skin per skeleton voxel
  mesh.vertices / faces / colors / skin   the AniGenMeshExtractResult
  skl.joints / parents / conf_j / conf_p / skin / positions   the skeleton
  skl.joints_grouped, skl.parents_grouped, skl.skin_joints, skin_pred
  group.*                           mean_shift_grouping on a synthetic set
                                    (5 tight clusters, stray and low-confidence points)
"""
import json, os, sys, shutil, types

import numpy as np
import torch
from safetensors.torch import save_file

src, td = sys.argv[1], sys.argv[2]
os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_BACKEND"] = "spconv"
os.environ["SPARSE_ATTN_BACKEND"] = "xformers"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis_backends  # noqa: E402

trellis_backends.install(spconv=True, xformers=True, utils3d=False, kaolin=True)
ed = types.ModuleType("easydict")
ed.EasyDict = type("EasyDict", (dict,), {"__getattr__": dict.__getitem__, "__setattr__": dict.__setitem__})
sys.modules["easydict"] = ed


class _KNN:
    def __init__(self, dists, idx):
        self.dists, self.idx, self.knn = dists, idx, None

    def __iter__(self):
        return iter((self.dists, self.idx, self.knn))


def knn_points(p1, p2, K=1, norm=2, return_nn=False, **kw):
    d2 = ((p1[:, :, None, :] - p2[:, None, :, :]) ** 2).sum(-1)
    d, i = torch.topk(d2, K, dim=-1, largest=False, sorted=True)
    return _KNN(d, i)


def ball_query(p1, p2, K=500, radius=0.2, return_nn=True, **kw):
    B, N, _ = p1.shape
    idx = torch.full((B, N, K), -1, dtype=torch.long)
    dists = torch.zeros(B, N, K, dtype=p1.dtype)
    r2 = radius * radius
    for b in range(B):
        d2 = ((p1[b][:, None, :] - p2[b][None, :, :]) ** 2).sum(-1)
        for n in range(N):
            hit = torch.nonzero(d2[n] < r2).flatten()[:K]
            idx[b, n, :len(hit)] = hit
            dists[b, n, :len(hit)] = d2[n, hit]
    return dists, idx, None


p3 = types.ModuleType("pytorch3d")
p3ops = types.ModuleType("pytorch3d.ops")
p3ops.knn_points, p3ops.ball_query = knn_points, ball_query
p3.ops = p3ops
sys.modules["pytorch3d"], sys.modules["pytorch3d.ops"] = p3, p3ops

A = os.path.join(src, "anigen")
for name, sub in [("anigen", ""), ("anigen.models", "models"),
                  ("anigen.models.structured_latent_vae", "models/structured_latent_vae"),
                  ("anigen.representations", "representations")]:
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(A, sub)]
    sys.modules[name] = m
import anigen.representations.mesh as rmesh  # noqa: E402
sys.modules["anigen.representations"].MeshExtractResult = rmesh.MeshExtractResult
import anigen.models.structured_latent_vae.anigen_decoder as D  # noqa: E402
from anigen.representations.skeleton.grouping import mean_shift_grouping  # noqa: E402
from anigen.modules import sparse as sp  # noqa: E402

GROUPS = 4
_sub_init = D.SparseSubdivideBlock3d.__init__
D.SparseSubdivideBlock3d.__init__ = lambda self, channels, resolution, out_channels=None, num_groups=32, **kw: \
    _sub_init(self, channels, resolution, out_channels=out_channels, num_groups=GROUPS, **kw)
_m_init = D.AniGenSparseFeatures2Mesh.__init__
D.AniGenSparseFeatures2Mesh.__init__ = lambda self, device="cuda", **kw: _m_init(self, device="cpu", **kw)

R = 8
args = dict(resolution=R, model_channels=64, model_channels_skl=32, model_channels_skin=32, latent_channels=8,
            latent_channels_skl=4, latent_channels_vertskin=8, num_blocks=2, num_heads=4, num_heads_skl=2,
            num_heads_skin=2, skin_cross_from_groupped=False, h_skin_unet_num_levels=-1,
            skin_decoder_config={"model_type": "tree", "skin_feat_channels": 4, "model_channels": 16, "num_blocks": 2,
                                 "vert_cross_blocks_num": 0},
            attn_mode_cross="swin", upsample_skl=False, skl_defined_on_center=True, mlp_ratio=4, attn_mode="swin",
            window_size=4, use_fp16=False,
            representation_config={"use_color": True, "use_conf_jp": True, "use_conf_skin": False},
            use_pretrain_branch=True, freeze_pretrain_branch=True, skin_cross_from_geo=False,
            skl_cross_from_geo=False, skin_skl_cross=False, normalize_z=False, normalize_scale=1.0,
            jp_residual_fields=True, jp_hyper_continuous=True)
torch.manual_seed(40)
dec = D.AniGenElasticSLatMeshDecoder(**json.loads(json.dumps(args)))
with torch.no_grad():
    for n, p in dec.named_parameters():
        if "gamma" in n or ("norm" in n and n.endswith("weight")) or (".act_layers.0." in n or ".out_layers.1." in n) and n.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif p.dim() >= 2:
            p.normal_(0, 1 / np.sqrt(p[0].numel()))
        else:
            p.normal_(0, 0.1)
    dec.out_layer_skl.weight.mul_(0.3)  # joint / parent offsets within about a voxel
    dec.out_layer.bias[:8].add_(0.4)    # SDF: a mix of inside and outside corners
dec.eval()

out = os.path.join(td, "anigen-tiny", "slat_dae")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(os.path.join(out, "ckpts"))
json.dump({"models": {"decoder": {"name": "AniGenElasticSLatMeshDecoder", "args": {**args, "num_groups": GROUPS}}}},
          open(os.path.join(out, "config.json"), "w"), indent=2)
torch.save(dec.state_dict(), os.path.join(out, "ckpts", "decoder_final.pt"))


def grid(cells, seed):
    g = torch.Generator().manual_seed(seed)
    c = torch.tensor(cells, dtype=torch.int32)
    c = c[torch.randperm(len(c), generator=g)]
    return torch.cat([torch.zeros(len(c), 1, dtype=torch.int32), c], 1)


shape_cells = [[x, y, z] for x in range(2, 5) for y in range(3, 5) for z in range(2, 4)]  # 12 voxels
skl_cells = [[3, 3, z] for z in range(1, 7)] + [[x, 4, 3] for x in range(1, 7) if x != 3]  # 11 voxels
coords, coords_skl = grid(shape_cells, 1), grid(skl_cells, 2)
torch.manual_seed(41)
x = sp.SparseTensor(feats=torch.randn(len(coords), 16), coords=coords)
x_skl = sp.SparseTensor(feats=torch.randn(len(coords_skl), 4), coords=coords_skl)
ref = {"coords": coords[:, 1:].float(), "coords_skl": coords_skl[:, 1:].float(), "x": x.feats, "x_skl": x_skl.feats}

captured = {}
_rep = dec.to_representation
_rep_skl = dec.to_representation_skl
dec.to_representation = lambda h: (captured.__setitem__("h", h), _rep(h))[1]
dec.to_representation_skl = lambda h: (captured.__setitem__("h_skl", h), _rep_skl(h))[1]
with torch.no_grad():
    meshes, skeletons = dec(x, x_skl)
mesh, skl = meshes[0], skeletons[0]
ref["feats"] = captured["h"].feats
ref["fine"] = captured["h"].coords[:, 1:].float()
ref["skl"] = captured["h_skl"].feats
ref["mesh.vertices"] = mesh.vertices
ref["mesh.faces"] = mesh.faces.float()
ref["mesh.colors"] = mesh.vertex_attrs
ref["mesh.skin"] = mesh.vertex_skin_feats
for k in ["joints", "parents", "conf_j", "conf_p", "positions"]:
    ref["skl." + k] = skl[k]
ref["skl.skin"] = skl.skin_feats
ref["skl.joints_grouped"] = skl.joints_grouped
ref["skl.parents_grouped"] = skl.parents_grouped.float()
ref["skl.skin_joints"] = skl.skin_feats_joints
ref["skin_pred"] = skl.skin_pred

# mean_shift_grouping on a synthetic set: 5 clusters of 6-8 points within ~0.002, their parents
# around another cluster's centre, 4 stray points, and some confidences under the 0.5 threshold.
g = torch.Generator().manual_seed(5)
centres = torch.rand(5, 3, generator=g) - 0.5
pts, par, cj, cp = [], [], [], []
for i, c in enumerate(centres):
    n = 6 + i % 3
    pts.append(c + 0.0015 * torch.randn(n, 3, generator=g))
    pc = centres[(i + 1) % 5] if i else c  # cluster 0 is its own parent (a root)
    par.append(pc + 0.0015 * torch.randn(n, 3, generator=g))
    cj.append(0.55 + 0.4 * torch.rand(n, 1, generator=g))
    cp.append(0.55 + 0.4 * torch.rand(n, 1, generator=g))
pts.append(torch.rand(4, 3, generator=g) - 0.5)
par.append(torch.rand(4, 3, generator=g) - 0.5)
cj.append(torch.tensor([[0.9], [0.3], [0.8], [0.7]]))
cp.append(torch.tensor([[0.9], [0.9], [0.2], [0.7]]))
J, P, CJ, CP = torch.cat(pts), torch.cat(par), torch.cat(cj), torch.cat(cp)
perm = torch.randperm(len(J), generator=g)
J, P, CJ, CP = J[perm], P[perm], CJ[perm], CP[perm]
gj, gp = mean_shift_grouping(J, P, CJ, CP)
ref.update({"group.joints": J, "group.parents": P, "group.conf_j": CJ, "group.conf_p": CP,
            "group.out_joints": gj, "group.out_parents": gp.float()})

for k, t in ref.items():
    print(k, tuple(t.shape))
print("mesh", mesh.vertices.shape[0], "vertices", mesh.faces.shape[0], "faces; joints", skl.joints_grouped.shape[0],
      "parents", skl.parents_grouped.tolist(), "; synthetic groups", gj.shape[0], gp.tolist())
save_file({k: t.detach().float().contiguous() for k, t in ref.items()}, os.path.join(td, "anigen-dec.safetensors"))

#!/usr/bin/env python3
"""Tiny AniGen stage-2 references (VAST-AI-Research/AniGen's own modules,
CPU, F32) for models/anigen_slat_test.go.

    python -I scripts/verify/ref_anigen_slat.py <AniGen checkout> <models/testdata>

Builds a seeded tiny AniGenElasticSLatFlowModel in the release layout
(anigen-tiny/slat_flow/config.json {"models": {"denoiser": {...}},
"dataset": {"args": {"normalization": ...}}} + ckpts/denoiser.pt): three
sparse branches (shape 8 + vertex-skin 8 latent channels on the same
voxels, skeleton 4 on its own) at resolution 8, patch size 2 (one io stage
of two SparseResBlock3d each way, down / up by 2, skips), 2
ModulatedSparseTransformerCrossBlocks per branch with qk RMS norm and a
context LayerNorm: the shape blocks attend to the image tokens, the skin
blocks to the skeleton's hidden states (plus the per-block geo -> skin
linear adapters), the skeleton blocks to the skin's; joint-number
conditioning (Fourier features -> MLP, or the unconditional embedding for
joints_num <= 0) added to the skin / skeleton time embeddings. Widths
differ per branch (32 / 2 heads, 16 / 2 heads, 16 / 1 head) so head dims
16 and 8 both appear. Every parameter is random.

AniGen's sparse modules run with SPARSE_BACKEND=spconv and
SPARSE_ATTN_BACKEND=xformers on the plain-PyTorch stand-ins of
trellis_backends.py (SubMConv3d, memory_efficient_attention with
BlockDiagonalMask, also for the sparse-to-sparse cross attention).

Writes anigen-slat.safetensors: the coords of both grids, one forward
(t 600, joints_num 15) and an AniGenFlowEulerCfgSampler run (3 steps, cfg
3, joints_num 15 / neg_joints_num 0, zero negative conditioning) from the
recorded noise, plus its de-normalised samples (dataset.args.normalization
mean / std, mean_skl / std_skl).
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

trellis_backends.install(spconv=True, xformers=True, utils3d=False)
ed = types.ModuleType("easydict")
ed.EasyDict = type("EasyDict", (dict,), {"__getattr__": dict.__getitem__, "__setattr__": dict.__setitem__})
sys.modules["easydict"] = ed
for name, sub in [("anigen", ""), ("anigen.pipelines", "pipelines")]:
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(src, "anigen", sub)]
    sys.modules[name] = m
from anigen.models.anigen_structured_latent_flow import AniGenElasticSLatFlowModel  # noqa: E402
from anigen.modules import sparse as sp  # noqa: E402
from anigen.pipelines.samplers.anigen_flow_euler import AniGenFlowEulerCfgSampler  # noqa: E402

assert sp.BACKEND == "spconv" and sp.ATTN == "xformers", (sp.BACKEND, sp.ATTN)

args = dict(resolution=8, in_channels=8, in_channels_vert_skin=8, in_channels_skl=4, out_channels=8,
            out_channels_vert_skin=8, out_channels_skl=4, model_channels=32, model_channels_vert_skin=16,
            model_channels_skl=16, cond_channels=24, num_blocks=2, num_heads=2, num_heads_vert_skin=2,
            num_heads_skl=1, mlp_ratio=4, patch_size=2, num_io_res_blocks=2, num_io_res_blocks_vert_skin=2,
            num_io_res_blocks_skl=2, io_block_channels=[8], io_block_channels_vert_skin=[8],
            io_block_channels_skl=[8], pe_mode="ape", qk_rms_norm=True, use_joint_num_cond=True, use_fp16=False,
            use_pretrain_branch=True, freeze_pretrain_branch=True)
mean = [-2.1687545776367188, -0.004347046371549368, -0.13352349400520325, -0.08418072760105133,
        -0.5271206498146057, 0.7238689064979553, -1.1414450407028198, 1.2039363384246826] + [0] * 8
std = [2.377650737762451, 2.386378288269043, 2.124418020248413, 2.1748552322387695, 2.663944721221924,
       2.371192216873169, 2.6217446327209473, 2.684523105621338] + [1] * 8
norm = {"mean": mean, "std": std, "mean_skl": [0.1, 0, 0, -0.2], "std_skl": [1, 1.5, 1, 0.5]}

torch.manual_seed(30)
m = AniGenElasticSLatFlowModel(**args)
with torch.no_grad():
    for n, p in m.named_parameters():
        if "gamma" in n or ("norm" in n and n.endswith("weight")):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif p.dim() >= 2:
            p.normal_(0, 1 / np.sqrt(p[0].numel()))
        else:
            p.normal_(0, 0.1)
m.eval()

out = os.path.join(td, "anigen-tiny", "slat_flow")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(os.path.join(out, "ckpts"))
json.dump({"models": {"denoiser": {"name": "AniGenElasticSLatFlowModel", "args": args}},
           "dataset": {"name": "AniGenImageConditionedSLat", "args": {"normalization": norm}},
           "trainer": {"name": "AniGenImageConditionedSparseFlowMatchingCFGTrainer", "args": {}}},
          open(os.path.join(out, "config.json"), "w"), indent=2)
torch.save(m.state_dict(), os.path.join(out, "ckpts", "denoiser.pt"))


def grid(n, seed):
    g = torch.Generator().manual_seed(seed)
    box = torch.stack(torch.meshgrid(*[torch.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pick = torch.randperm(box.shape[0], generator=g)[:n]
    return torch.cat([torch.zeros(n, 1, dtype=torch.int32), box[pick].int()], 1)


coords, coords_skl = grid(90, 1), grid(40, 2)
torch.manual_seed(31)
cond = torch.randn(1, 5, 24)
x = sp.SparseTensor(feats=torch.randn(90, 16), coords=coords)
x_skl = sp.SparseTensor(feats=torch.randn(40, 4), coords=coords_skl)
noise = sp.SparseTensor(feats=torch.randn(90, 16), coords=coords)
noise_skl = sp.SparseTensor(feats=torch.randn(40, 4), coords=coords_skl)
ref = {"coords": coords[:, 1:].float(), "coords_skl": coords_skl[:, 1:].float(), "cond": cond,
       "x": x.feats, "x_skl": x_skl.feats, "noise": noise.feats, "noise_skl": noise_skl.feats}
with torch.no_grad():
    v, vs = m(x, x_skl, torch.tensor([600.0]), cond, joints_num=15)
    ref["v"], ref["v_skl"] = v.feats, vs.feats
    vu, vus = m(x, x_skl, torch.tensor([600.0]), cond, joints_num=0)
    ref["v_uncond"], ref["v_skl_uncond"] = vu.feats, vus.feats
    s = AniGenFlowEulerCfgSampler(sigma_min=1e-5)
    o = s.sample(m, noise, noise_skl, cond=cond, neg_cond=torch.zeros_like(cond), steps=3, cfg_strength=3.0,
                 verbose=False, joints_num=15, neg_joints_num=0)
    ref["z"], ref["z_skl"] = o.samples.feats, o.samples_skl.feats
    ref["slat"] = o.samples.feats * torch.tensor(std) + torch.tensor(mean)
    ref["slat_skl"] = o.samples_skl.feats * torch.tensor(norm["std_skl"]) + torch.tensor(norm["mean_skl"])
for k, t in ref.items():
    print(k, tuple(t.shape), float(t.abs().mean()))
save_file({k: t.detach().float().contiguous() for k, t in ref.items()}, os.path.join(td, "anigen-slat.safetensors"))

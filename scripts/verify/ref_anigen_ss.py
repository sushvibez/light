#!/usr/bin/env python3
"""Tiny AniGen stage-1 references (VAST-AI-Research/AniGen's own modules,
CPU, F32) for models/anigen_ss_test.go.

    python -I scripts/verify/ref_anigen_ss.py <AniGen checkout> <models/testdata>

Builds seeded tiny AniGenSparseStructureFlowModel checkpoints in AniGen's
release layout (<name>/config.json {"denoiser": {"name", "args"}} +
<name>/ckpts/denoiser.pt, a torch.save'd state dict): "duet" (per-block
linear adapters both ways, as ss_flow_duet / ss_flow_epic) and "solo" (the
skeleton blocks cross-attend to the shape stream's hidden states through a
context LayerNorm, as ss_flow_solo), resolution 4, model channels 32
(skeleton 16), 2 blocks, 2 heads, conditioning (1, 5, 24); and an
AniGenSparseStructureDecoder (ss_dae/config.json {"decoder": ...} +
ckpts/decoder_final.pt) with channels [8, 4] (one 2x upsampling per
branch). Every parameter is random (the released init zeroes the adapters
and output layers). Writes anigen-tiny/ and anigen-ss.safetensors: one
forward of each flow (both outputs), a 3-step AniGenFlowEulerCfgSampler run
(cfg 7.5, rescale_t 1, zero negative conditioning) for each, and the
decoder's two logit grids of the duet samples.
"""
import json, os, sys, shutil, types

import torch
from safetensors.torch import save_file

src, td = sys.argv[1], sys.argv[2]
os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_ATTN_BACKEND"] = "xformers"  # a name only: skips probing for flash_attn / xformers (dense modules here)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis_backends  # noqa: E402  (spconv / xformers stand-ins: the sparse package imports them; unused here)
trellis_backends.install(spconv=True, xformers=True, utils3d=False)
ed = types.ModuleType("easydict")  # the samplers' only use: attribute access on a dict
ed.EasyDict = type("EasyDict", (dict,), {"__getattr__": dict.__getitem__, "__setattr__": dict.__setitem__})
sys.modules["easydict"] = ed
pkg = types.ModuleType("anigen")  # skip anigen/__init__.py (renderers, pipelines' CUDA deps)
pkg.__path__ = [os.path.join(src, "anigen")]
sys.modules["anigen"] = pkg
pp = types.ModuleType("anigen.pipelines")  # skip pipelines/__init__.py (rembg, the image pipeline)
pp.__path__ = [os.path.join(src, "anigen", "pipelines")]
sys.modules["anigen.pipelines"] = pp
from anigen.models.anigen_sparse_structure_flow import AniGenSparseStructureFlowModel
from anigen.models.anigen_sparse_structure_vae import AniGenSparseStructureDecoder

out = os.path.join(td, "anigen-tiny")
if os.path.exists(out):
    shutil.rmtree(out)

base = dict(resolution=4, in_channels=8, in_channels_skl=4, model_channels=32, model_channels_skl=16, cond_channels=24,
            out_channels=8, out_channels_skl=4, num_blocks=2, num_heads=2, mlp_ratio=4, patch_size=1, pe_mode="ape",
            qk_rms_norm=True, use_fp16=False, use_pretrain_branch=True, freeze_pretrain_branch=True)
variants = {
    "ss_flow_duet": dict(base, adapter_ss_to_skl=True, adapter_skl_to_ss=True),
    "ss_flow_solo": dict(base, adapter_ss_to_skl=False, adapter_skl_to_ss=False, skl_cross_from_ss=True),
}
dec_args = dict(out_channels=1, out_channels_skl=1, latent_channels=8, latent_channels_skl=4, num_res_blocks=1,
                num_res_blocks_middle=1, channels=[8, 4], use_fp16=False, encode_global=False, encode_global_skl=False,
                use_pretrain_branch=True, freeze_pretrain_branch=True, normalize_z=False, normalize_z_skl=False)


def randomize(m, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("gamma") or ("norm" in n and n.endswith("weight")):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.15 * torch.randn_like(p))
    return m.eval()


def save(m, name, kind, cls, args, ckpt):
    d = os.path.join(out, name)
    os.makedirs(os.path.join(d, "ckpts"), exist_ok=True)
    json.dump({kind: {"name": cls, "args": args}}, open(os.path.join(d, "config.json"), "w"), indent=2)
    torch.save({k: v for k, v in m.state_dict().items() if k not in ("pos_emb", "pos_emb_skl")},
               os.path.join(d, "ckpts", ckpt))


R = 4
torch.manual_seed(1)
cond = torch.randn(1, 5, 24)
x = torch.randn(1, 8, R, R, R)
x_skl = torch.randn(1, 4, R, R, R)
noise = torch.randn(1, 8, R, R, R)
noise_skl = torch.randn(1, 4, R, R, R)
ref = {"cond": cond, "x": x, "x_skl": x_skl, "noise": noise, "noise_skl": noise_skl}
steps, cfg = 3, 7.5


def sample(model):
    """AniGenFlowEulerCfgSampler.sample (sigma_min 1e-5, rescale_t 1)."""
    try:
        from anigen.pipelines.samplers.anigen_flow_euler import AniGenFlowEulerCfgSampler
        s = AniGenFlowEulerCfgSampler(sigma_min=1e-5)
        o = s.sample(model, noise, noise_skl, cond=cond, neg_cond=torch.zeros_like(cond), steps=steps,
                     cfg_strength=cfg, verbose=False)
        return o.samples, o.samples_skl
    except ImportError as e:  # the sampler package pulls in the sparse backends
        print("sampler import failed (", e, "): the same loop inline")
        import numpy as np
        a, b = noise, noise_skl
        ts = np.linspace(1, 0, steps + 1)
        for t, tp in zip(ts[:-1], ts[1:]):
            tt = torch.tensor([1000 * t], dtype=torch.float32)
            v, vs = model(a, b, tt, cond)
            nv, nvs = model(a, b, tt, torch.zeros_like(cond))
            v, vs = (1 + cfg) * v - cfg * nv, (1 + cfg) * vs - cfg * nvs
            a, b = a - (t - tp) * v, b - (t - tp) * vs
        return a, b


with torch.no_grad():
    for i, (name, args) in enumerate(variants.items()):
        m = randomize(AniGenSparseStructureFlowModel(**args), 10 + i)
        save(m, name, "denoiser", "AniGenSparseStructureFlowModel", args, "denoiser.pt")
        v, vs = m(x, x_skl, torch.tensor([600.0]), cond)
        z, zs = sample(m)
        ref.update({name + ".v": v, name + ".v_skl": vs, name + ".z": z, name + ".z_skl": zs})
        print(name, tuple(v.shape), tuple(vs.shape), z.abs().mean().item(), zs.abs().mean().item())
    dec = randomize(AniGenSparseStructureDecoder(**dec_args), 20)
    save(dec, "ss_dae", "decoder", "AniGenSparseStructureDecoder", dec_args, "decoder_final.pt")
    lo, lo_skl = dec(ref["ss_flow_duet.z"], ref["ss_flow_duet.z_skl"])
    ref.update({"dec.logits": lo, "dec.logits_skl": lo_skl})
    print("decoder", tuple(lo.shape), tuple(lo_skl.shape), (lo > 0).float().mean().item(), (lo_skl > 0).float().mean().item())
save_file({k: v.contiguous().float() for k, v in ref.items()}, os.path.join(td, "anigen-ss.safetensors"))

#!/usr/bin/env python3
"""Tiny TRELLIS.2 reference (microsoft/TRELLIS.2, CPU, F32) for
models/trellis2_test.go and diffusion/trellis2_test.go.

    python -I scripts/verify/ref_trellis2.py <TRELLIS.2 src> <out dir>

<TRELLIS.2 src> is a checkout of github.com/microsoft/TRELLIS.2 (trellis2/
and o-voxel/); <out dir> is diffusion/testdata/trellis2-tiny. TRELLIS.2's
own classes run unchanged (Trellis2ImageTo3DPipeline, SparseStructureFlowModel,
SLatFlowModel, SparseStructureDecoder, FlexiDualGridVaeDecoder,
SparseUnetVaeDecoder, FlowEulerGuidanceIntervalSampler, DinoV3FeatureExtractor
on transformers' DINOv3ViTModel, o_voxel's flexible_dual_grid_to_mesh,
MeshWithVoxel.query_vertex_attrs); the compiled FlexGEMM / o-voxel / CuMesh /
xformers calls are replaced by the plain-PyTorch stand-ins in
scripts/verify/trellis2_backends.py, which documents each one. Dense
attention runs on ATTN_BACKEND=sdpa. Under transformers 5, whose
DINOv3ViTModel keeps its layers under .model, extract_features is given
model.layer = model.model.layer (the same modules). Needs torch,
torchvision, transformers (DINOv3) and safetensors.

Builds seeded tiny models with random weights (flows rounded to BF16 and
the decoders to F16, saved in those dtypes as the released checkpoints;
the reference computes in F32 from the rounded values):
  dinov3          DINOv3ViTModel: 64 wide, 2 layers, 2 heads, patch 16,
                  4 registers
  ss_flow         SparseStructureFlowModel: resolution 4, 8 channels, 64
                  wide, 2 blocks, 2 heads, RoPE, share_mod, qk RMS norms
  ss_dec          SparseStructureDecoder (TRELLIS v1's, as pipeline.json
                  borrows it): 4^3 -> 16^3 occupancy logits
  shape_flow_lr / shape_flow_hr / tex_flow   SLatFlowModel (sparse DiT,
                  RoPE over the voxel coords); tex takes the normalised
                  shape latent as concat_cond (16 in, 8 out)
  shape_dec       FlexiDualGridVaeDecoder: 5 stages [32, 32, 16, 16, 8],
                  ConvNeXt blocks, 4 SparseResBlockC2S3d upsamplings with
                  predicted subdivision, resolution 256
  tex_dec         SparseUnetVaeDecoder, same shape, guided by the shape
                  decoder's subdivisions, 6 PBR channels
plus pipeline.json (the released sampler settings). It then runs the
pipeline's own methods at tiny sizes (sparse structure at 8^3, the
1024_cascade path with lr_resolution 128 and resolution 256) with
torch.manual_seed(42) and records (ref.safetensors):
  dino.*          get_cond's tokens for a 32 x 32 and a 48 x 48 image
  ssflow.*, slatflow.*, texflow.*   one forward each
  ss.*            sample_sparse_structure: noise, decoder logits, coords
                  after the 2x max-pool (the decoder's output bias is set
                  so about 25 of the 8^3 voxels are occupied)
  cas.*           sample_shape_slat_cascade: both noises, the LR latent,
                  the decoder's upsampled coords, the HR coords, the shape
                  latent (un-normalised)
  tex.*           sample_tex_slat: noise, texture latent
  sdec.*, tdec.*  the decoders' outputs (before the mesh / *0.5+0.5)
  mesh.*          flexible_dual_grid_to_mesh's vertices and faces (before
                  CuMesh's fill_holes) and query_vertex_attrs on them
Weights are redrawn (seed + 1) until every hard decision (occupancy,
subdivision and intersection logits, quad splits) is at least 1e-4 away
from its threshold, so F32 rounding differences cannot flip one.
"""
import json
import os
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file

src, out_dir = sys.argv[1:3]
os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_ATTN_BACKEND"] = "xformers"
os.environ["SPARSE_CONV_BACKEND"] = "flex_gemm"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis2_backends  # noqa: E402

trellis2_backends.install(src)
trellis2_backends.cpu_only()


def stub_package(name, path):
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m
    return m


T = os.path.join(src, "trellis2")
sys.path.insert(0, src)
stub_package("trellis2", T)
stub_package("trellis2.pipelines", os.path.join(T, "pipelines"))
stub_package("trellis2.modules", os.path.join(T, "modules"))
stub_package("trellis2.utils", os.path.join(T, "utils"))
rembg = types.ModuleType("trellis2.pipelines.rembg")
sys.modules["trellis2.pipelines.rembg"] = rembg
try:
    import easydict  # noqa: F401
except ImportError:
    class EDict(dict):
        __getattr__ = dict.__getitem__

        def __setattr__(self, k, v):
            self[k] = v
    ed = types.ModuleType("easydict")
    ed.EasyDict = EDict
    sys.modules["easydict"] = ed

from transformers import DINOv3ViTConfig, DINOv3ViTModel  # noqa: E402
from trellis2 import models as T2M  # noqa: E402
from trellis2.modules import image_feature_extractor  # noqa: E402
from trellis2.modules.sparse import SparseTensor  # noqa: E402
from trellis2.pipelines import samplers  # noqa: E402
from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline  # noqa: E402
from trellis2.representations import MeshWithVoxel  # noqa: E402

os.makedirs(os.path.join(out_dir, "ckpts"), exist_ok=True)
torch.set_grad_enabled(False)

FLOW = dict(model_channels=64, cond_channels=64, num_blocks=2, num_heads=2, mlp_ratio=5.3334, pe_mode="rope",
            share_mod=True, initialization="scaled", qk_rms_norm=True, qk_rms_norm_cross=True)
UNET = dict(model_channels=[32, 32, 16, 16, 8], latent_channels=8, num_blocks=[1, 1, 1, 1, 0],
            block_type=["SparseConvNeXtBlock3d"] * 5, up_block_type=["SparseResBlockC2S3d"] * 4, block_args=[{}] * 5)
CONFIGS = {
    "ss_flow": ("SparseStructureFlowModel", dict(resolution=4, in_channels=8, out_channels=8, **FLOW), "bf16"),
    "ss_dec": ("SparseStructureDecoder", dict(out_channels=1, latent_channels=8, num_res_blocks=1,
                                              channels=[32, 16, 16]), "f16"),
    "shape_flow_lr": ("SLatFlowModel", dict(resolution=8, in_channels=8, out_channels=8, **FLOW), "bf16"),
    "shape_flow_hr": ("SLatFlowModel", dict(resolution=16, in_channels=8, out_channels=8, **FLOW), "bf16"),
    "tex_flow": ("SLatFlowModel", dict(resolution=16, in_channels=16, out_channels=8, **FLOW), "bf16"),
    "shape_dec": ("FlexiDualGridVaeDecoder", dict(resolution=256, **UNET), "f16"),
    "tex_dec": ("SparseUnetVaeDecoder", dict(out_channels=6, pred_subdiv=False, **UNET), "f16"),
}
SAMPLERS = {
    "sparse_structure_sampler": dict(steps=12, guidance_strength=7.5, guidance_rescale=0.7,
                                     guidance_interval=[0.6, 1.0], rescale_t=5.0),
    "shape_slat_sampler": dict(steps=12, guidance_strength=7.5, guidance_rescale=0.5,
                               guidance_interval=[0.6, 1.0], rescale_t=3.0),
    "tex_slat_sampler": dict(steps=12, guidance_strength=1.0, guidance_rescale=0.0,
                             guidance_interval=[0.6, 0.9], rescale_t=3.0),
}
SS_RES, LR_RES, HR_RES = 8, 128, 256
MARGIN = 1e-4


def randomize(model, gen, rnd):
    for name, p in model.named_parameters():
        if name.endswith("gamma"):
            v = 1 + 0.1 * torch.randn(p.shape, generator=gen)
        elif name.endswith("modulation"):
            v = torch.randn(p.shape, generator=gen) / p.numel() ** 0.5 * 2
        elif p.dim() >= 2:
            v = torch.randn(p.shape, generator=gen) / p[0].numel() ** 0.5
        elif "norm" in name and name.endswith("weight"):
            v = 1 + 0.1 * torch.randn(p.shape, generator=gen)
        else:
            v = 0.05 * torch.randn(p.shape, generator=gen)
        p.copy_(v.to(rnd).float())


def build(seed):
    gen = torch.Generator().manual_seed(seed)
    ms = {}
    for key, (cls, args, prec) in CONFIGS.items():
        m = getattr(T2M, cls)(**args).eval()
        randomize(m, gen, torch.bfloat16 if prec == "bf16" else torch.float16)
        ms[key] = m
    # Sparser structures than random weights give: fewer occupied voxels
    # and about two children per subdivided voxel.
    ms["ss_dec"].out_layer[2].bias.fill_(0)
    for dec in ("shape_dec", "tex_dec"):
        for stage in ms[dec].blocks:
            for b in stage:
                if hasattr(b, "to_subdiv"):
                    b.to_subdiv.bias.copy_((b.to_subdiv.bias - 1.0).half().float())
    return ms


def save_model(key, m, cls, args, prec):
    sd = {k: v.contiguous().to(torch.bfloat16 if prec == "bf16" else torch.float16)
          for k, v in m.state_dict().items() if k != "rope_phases"}
    a = dict(args)
    if cls in ("SparseStructureFlowModel", "SLatFlowModel"):
        a["dtype"] = "bfloat16"
    else:
        a["use_fp16"] = True
    with open(os.path.join(out_dir, "ckpts", key + ".json"), "w") as f:
        json.dump({"name": cls, "args": a}, f, indent=2)
    save_file(sd, os.path.join(out_dir, "ckpts", key + ".safetensors"))


# --- DINOv3 -----------------------------------------------------------------------
dcfg = DINOv3ViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                       patch_size=16, num_register_tokens=4, layerscale_value=0.5, rope_theta=100.0, image_size=32,
                       query_bias=True, key_bias=False, value_bias=True, proj_bias=True, mlp_bias=True)
torch.manual_seed(7)
dm = DINOv3ViTModel(dcfg).eval()
with torch.no_grad():
    for n, p in dm.named_parameters():
        if "norm" in n and n.endswith("weight"):
            p.copy_(1 + 0.1 * torch.randn_like(p))
        elif p.dim() == 1:
            p.copy_(0.05 * torch.randn_like(p))
ddir = os.path.join(out_dir, "dinov3")
dm.save_pretrained(ddir, safe_serialization=True)
for f in os.listdir(ddir):
    if f not in ("config.json", "model.safetensors"):
        os.remove(os.path.join(ddir, f))
extractor = image_feature_extractor.DinoV3FeatureExtractor(ddir)
if not hasattr(extractor.model, "layer"):
    # transformers 5 moved DINOv3ViTModel.layer under .model (the encoder);
    # extract_features iterates model.layer: give it the same modules.
    extractor.model.layer = extractor.model.model.layer

g = torch.Generator().manual_seed(11)
img_lr, img_hr = torch.rand(1, 3, 32, 32, generator=g), torch.rand(1, 3, 48, 48, generator=g)
norm = {k: (torch.randn(8, generator=g) * 0.5, torch.rand(8, generator=g) + 0.5) for k in ("shape", "tex")}


def margins(ms, rec):
    """Smallest distance of a hard decision from its threshold."""
    out = {}
    out["ss"] = rec["ss.logits"].abs().min().item()
    out["subdiv"] = min(t.abs().min().item() for t in rec["subdiv_logits"] + rec["cas_sub_logits"])
    h = rec["sdec.feats"]
    out["intersect"] = h[:, 3:6].abs().min().item()
    # Quad splits: |w0 w2 - w1 w3| relative to the larger product.
    c = rec["sdec.feats_coords"][:, 1:].tolist()
    index = {tuple(v): i for i, v in enumerate(c)}
    w = torch.nn.functional.softplus(h[:, 6]).tolist()
    offs = [[(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
            [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]]
    split = 1.0
    for i, v in enumerate(c):
        for a in range(3):
            if h[i, 3 + a] > 0:
                q = [index.get((v[0] + o[0], v[1] + o[1], v[2] + o[2])) for o in offs[a]]
                if None not in q:
                    p02, p13 = w[q[0]] * w[q[2]], w[q[1]] * w[q[3]]
                    split = min(split, abs(p02 - p13) / max(p02, p13))
    out["split"] = split
    return out


def run(seed, ss_bias=None):
    ms = build(seed)
    if ss_bias is not None:
        ms["ss_dec"].out_layer[2].bias.fill_(ss_bias)
    pipe = Trellis2ImageTo3DPipeline(
        models={
            "sparse_structure_flow_model": ms["ss_flow"], "sparse_structure_decoder": ms["ss_dec"],
            "shape_slat_flow_model_512": ms["shape_flow_lr"], "shape_slat_flow_model_1024": ms["shape_flow_hr"],
            "shape_slat_decoder": ms["shape_dec"], "tex_slat_flow_model_1024": ms["tex_flow"],
            "tex_slat_decoder": ms["tex_dec"],
        },
        sparse_structure_sampler=samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5),
        shape_slat_sampler=samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5),
        tex_slat_sampler=samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5),
        sparse_structure_sampler_params=SAMPLERS["sparse_structure_sampler"],
        shape_slat_sampler_params=SAMPLERS["shape_slat_sampler"],
        tex_slat_sampler_params=SAMPLERS["tex_slat_sampler"],
        shape_slat_normalization={"mean": norm["shape"][0].tolist(), "std": norm["shape"][1].tolist()},
        tex_slat_normalization={"mean": norm["tex"][0].tolist(), "std": norm["tex"][1].tolist()},
        image_cond_model=extractor, rembg_model=None, low_vram=False,
    )
    rec = {}
    noises = []
    randn = torch.randn

    def rec_randn(*a, **k):
        t = randn(*a, **k)
        noises.append(t.clone())
        return t

    hooks = []
    sub_logits = []

    def hook(name):
        def f(mod, inp, out):
            rec[name] = (out.feats if hasattr(out, "feats") else out).clone()
            if hasattr(out, "coords"):
                rec[name + "_coords"] = out.coords.clone()
        return f

    hooks.append(ms["ss_dec"].register_forward_hook(hook("ss.logits")))
    hooks.append(ms["shape_dec"].output_layer.register_forward_hook(hook("sdec.feats")))
    hooks.append(ms["tex_dec"].output_layer.register_forward_hook(hook("tdec.feats")))
    for stage in ms["shape_dec"].blocks:
        for b in stage:
            if hasattr(b, "to_subdiv"):
                hooks.append(b.to_subdiv.register_forward_hook(lambda m, i, o: sub_logits.append(o.feats.clone())))
    up = ms["shape_dec"].upsample

    def upsample(x, upsample_times):
        rec["cas.slat_lr"] = x.feats.clone()
        c = up(x, upsample_times)
        rec["cas.up_coords"] = c.clone()
        print(f"  upsampled {x.coords.shape[0]} -> {c.shape[0]}", file=sys.stderr)
        return c

    ms["shape_dec"].upsample = upsample

    torch.randn = rec_randn
    try:
        torch.manual_seed(42)
        cond_lr = pipe.get_cond(img_lr.clone(), 32)
        cond_hr = pipe.get_cond(img_hr.clone(), 48)
        coords = pipe.sample_sparse_structure(cond_lr, SS_RES, 1, {})
        rec["ss.noise"] = noises[-1]
        print(f"  ss coords {coords.shape[0]}, logits > 0: {(rec['ss.logits'] > 0).sum().item()}", file=sys.stderr)
        shape_slat, res = pipe.sample_shape_slat_cascade(
            cond_lr, cond_hr, ms["shape_flow_lr"], ms["shape_flow_hr"], LR_RES, HR_RES, coords, {}, 49152)
        rec["cas.noise_lr"], rec["cas.noise_hr"] = noises[-2], noises[-1]
        n_sub = len(sub_logits)
        tex_slat = pipe.sample_tex_slat(cond_hr, ms["tex_flow"], shape_slat, {})
        rec["tex.noise"] = noises[-1]
        rec["cas_sub_logits"] = sub_logits[:n_sub]  # the cascade's upsampling (recorded through cas.up_coords)
        del sub_logits[:n_sub]
        meshes, subs = pipe.decode_shape_slat(shape_slat, res)
        rec["subdiv_logits"] = list(sub_logits)
        tex_voxels = pipe.decode_tex_slat(tex_slat, subs)
    finally:
        torch.randn = randn
        for h in hooks:
            h.remove()
        ms["shape_dec"].upsample = up
    m = margins(ms, rec)
    print(f"seed {seed}: margins {m}", file=sys.stderr)
    return ms, pipe, rec, dict(cond_lr=cond_lr, cond_hr=cond_hr, coords=coords, shape_slat=shape_slat, res=res,
                              tex_slat=tex_slat, mesh=meshes[0], tex=tex_voxels, subs=subs), m


def pick_ss_bias(seed):
    """The occupancy bias that leaves about 25 of the 8^3 pooled voxels: a
    first pass with bias 0 (the decoder does not change the sampled latent)
    gives the logits; the bias sits halfway between two of them."""
    ms = build(seed)
    pipe = Trellis2ImageTo3DPipeline(
        models={"sparse_structure_flow_model": ms["ss_flow"], "sparse_structure_decoder": ms["ss_dec"]},
        sparse_structure_sampler=samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5),
        sparse_structure_sampler_params=SAMPLERS["sparse_structure_sampler"],
        image_cond_model=extractor, rembg_model=None, low_vram=False)
    torch.manual_seed(42)
    cond = pipe.get_cond(img_lr.clone(), 32)
    got = {}
    h = ms["ss_dec"].register_forward_hook(lambda m, i, o: got.setdefault("l", o.clone()))
    pipe.sample_sparse_structure(cond, SS_RES, 1, {})
    h.remove()
    pooled = torch.nn.functional.max_pool3d(got["l"], 2, 2, 0).flatten().sort(descending=True).values
    return -float(pooled[24] + pooled[25]) / 2


seed = 1
while True:
    ms, pipe, rec, out, m = run(seed, pick_ss_bias(seed))
    # Quad splits: w02 vs w13 of each quad.
    mesh = out["mesh"]
    if min(m.values()) >= MARGIN:
        break
    seed += 1
    if seed > 40:
        raise SystemExit("no seed with safe margins")

for key, (cls, args, prec) in CONFIGS.items():
    save_model(key, ms[key], cls, args, prec)

pj = {
    "name": "Trellis2ImageTo3DPipeline",
    "args": {
        "models": {
            "sparse_structure_decoder": "ckpts/ss_dec",
            "sparse_structure_flow_model": "ckpts/ss_flow",
            "shape_slat_decoder": "ckpts/shape_dec",
            "shape_slat_flow_model_512": "ckpts/shape_flow_lr",
            "shape_slat_flow_model_1024": "ckpts/shape_flow_hr",
            "tex_slat_decoder": "ckpts/tex_dec",
            "tex_slat_flow_model_1024": "ckpts/tex_flow",
        },
        **{k: {"name": "FlowEulerGuidanceIntervalSampler", "args": {"sigma_min": 1e-5}, "params": v}
           for k, v in SAMPLERS.items()},
        "shape_slat_normalization": {"mean": norm["shape"][0].tolist(), "std": norm["shape"][1].tolist()},
        "tex_slat_normalization": {"mean": norm["tex"][0].tolist(), "std": norm["tex"][1].tolist()},
        "image_cond_model": {"name": "DinoV3FeatureExtractor", "args": {"model_name": "dinov3"}},
        "rembg_model": {"name": "BiRefNet", "args": {"model_name": "briaai/RMBG-2.0"}},
        "default_pipeline_type": "1024_cascade",
    },
}
with open(os.path.join(out_dir, "pipeline.json"), "w") as f:
    json.dump(pj, f, indent=4)

# --- single forwards ---------------------------------------------------------------
g = torch.Generator().manual_seed(5)
x = torch.randn(1, 8, 4, 4, 4, generator=g)
t = torch.tensor([600.0])
rec["ssflow.x"], rec["ssflow.out"] = x, ms["ss_flow"](x, t, out["cond_lr"]["cond"])
c = out["coords"]
xs = torch.randn(c.shape[0], 8, generator=g)
rec["slatflow.x"] = xs
rec["slatflow.out"] = ms["shape_flow_lr"](SparseTensor(xs, c), torch.tensor([637.5]), out["cond_lr"]["cond"]).feats
hc = out["shape_slat"].coords
xt = torch.randn(hc.shape[0], 8, generator=g)
cc = torch.randn(hc.shape[0], 8, generator=g)
rec["texflow.x"], rec["texflow.cond"] = xt, cc
rec["texflow.out"] = ms["tex_flow"](SparseTensor(xt, hc), torch.tensor([250.0]), out["cond_hr"]["cond"],
                                    concat_cond=SparseTensor(cc, hc)).feats

# --- mesh --------------------------------------------------------------------------
mesh = out["mesh"]
tex = out["tex"][0]
mv = MeshWithVoxel(mesh.vertices, mesh.faces, origin=[-0.5, -0.5, -0.5], voxel_size=1 / out["res"],
                   coords=tex.coords[:, 1:], attrs=tex.feats, voxel_shape=torch.Size([*tex.shape, *tex.spatial_shape]),
                   layout=pipe.pbr_attr_layout)
rec["mesh.attrs"] = mv.query_vertex_attrs()
rec["mesh.vertices"], rec["mesh.faces"] = mesh.vertices, mesh.faces

rec["dino.pixels_lr"], rec["dino.pixels_hr"] = img_lr, img_hr
rec["dino.tokens_lr"], rec["dino.tokens_hr"] = out["cond_lr"]["cond"], out["cond_hr"]["cond"]
rec["ss.coords"] = out["coords"]
rec["cas.coords_hr"] = out["shape_slat"].coords
rec["cas.slat"] = out["shape_slat"].feats
rec["tex.slat"] = out["tex_slat"].feats
rec["tdec.coords"] = tex.coords
rec["tex.attrs"] = tex.feats
rec["sdec.coords"] = rec.pop("sdec.feats_coords")
rec.pop("tdec.feats_coords", None)
for i, s in enumerate(out["subs"]):
    rec[f"sdec.sub{i}"] = (s.feats > 0).to(torch.uint8)  # subs are the to_subdiv logits
rec.pop("cas_sub_logits")
for i, s in enumerate(rec.pop("subdiv_logits")):
    rec[f"sdec.sublogits{i}"] = s
rec["meta.res"] = torch.tensor([out["res"]], dtype=torch.int32)
rec["meta.margins"] = torch.tensor([m["ss"], m["subdiv"], m["intersect"], m["split"]])
rec["meta.seed"] = torch.tensor([seed], dtype=torch.int32)
save = {}
for k, v in rec.items():
    v = v.detach().contiguous()
    save[k] = v.int() if v.dtype in (torch.int64, torch.int32) else (v if v.dtype == torch.uint8 else v.float())
save_file(save, os.path.join(out_dir, "ref.safetensors"))
print(f"seed {seed}; ss voxels {out['coords'].shape[0]}, cascade up {rec['cas.up_coords'].shape[0]}, "
      f"hr {hc.shape[0]}, final {tex.coords.shape[0]} at {out['res']}; mesh {mesh.vertices.shape[0]} v "
      f"{mesh.faces.shape[0]} f", file=sys.stderr)

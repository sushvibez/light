#!/usr/bin/env python3
"""Tiny Pixal3D reference (TencentARC/Pixal3D, CPU, F32) for
models/pixal3d_test.go and diffusion/pixal3d_test.go.

    python -I scripts/verify/ref_pixal3d.py <Pixal3D src> <TRELLIS.2 src> <NAF src> <out dir>

<Pixal3D src> is a checkout of github.com/TencentARC/Pixal3D (main, the
TRELLIS.2-based release: pixal3d/), <TRELLIS.2 src> one of
github.com/microsoft/TRELLIS.2 (only o-voxel/'s flexible_dual_grid.py is
read, as Pixal3D installs o_voxel from there), <NAF src> one of
github.com/valeoai/NAF (the feature upsampler Pixal3D's
DinoV3ProjFeatureExtractor loads through torch.hub) and <out dir>
models/testdata/pixal3d-tiny.

Pixal3D's own classes run unchanged: Pixal3DImageTo3DPipeline (its
get_proj_cond_ss / get_proj_cond_shape / sample_* methods and run()'s
cascade quantisation, copied below because run() does it inline),
DinoV3ProjFeatureExtractor with ProjGrid, SparseStructureFlowModel and
ElasticSLatFlowModel with image_attn_mode "proj" (per-block
(Sparse)ProjectAttention: cross attention to the CLS + register tokens plus
proj_linear of the projected features), the TRELLIS.2 decoders it ships,
FlowEulerGuidanceIntervalSampler, and NAF's own NAF module. The compiled
calls are replaced by scripts/verify/trellis2_backends.py's stand-ins
(FlexGEMM, o_voxel, CuMesh, xformers) and, for NATTEN, by na2d below: plain
PyTorch neighbourhood attention written from NATTEN's reference mask
(csrc/include/natten/cuda/reference/mask.hpp): the query at i of an axis of
length n with dilation d is in group r = i mod d at ig = i // d of a group of
length n // d + 1 - (r + d - n mod d) // d; its window starts at
max(ig - k // 2, 0) + (ig + k // 2 >= L) * (L - k // 2 - ig - 1) (odd k,
stride 1) and takes k positions of its group; softmax(q.k / sqrt(D)) over the
k x k window times v (v may be wider than q / k, as NAF's DINO values are).
Under transformers 5, extract_features is given model.layer =
model.model.layer (the same modules), as in ref_trellis2.py.

Tiny seeded models with random weights (flows rounded to BF16 and the
decoders to F16, saved in those dtypes; F32 compute from the rounded
values):
  dinov3      DINOv3ViTModel: 64 wide, 2 layers, 2 heads, patch 16, 4 registers
  naf         NAF(dim=32), otherwise the released hyper-parameters (4 attention
              and 4 RoPE heads, 9 x 9 window, RoPE base 100, 2 encoder layers)
  ss_flow     SparseStructureFlowModel, resolution 4, proj (64 in)
  shape_flow_lr / shape_flow_hr / tex_flow   ElasticSLatFlowModel, proj (128
              in: DINO + NAF features), tex with concat_cond (16 in, 8 out)
  ss_dec, shape_dec, tex_dec   as ref_trellis2.py (smaller)
The image-cond stages are the released ones scaled down: sparse structure
at 160 px on the 4^3 grid; LR shape at 160 px on the 8^3 grid, NAF to 160;
HR shape at 320 px on the HR grid (256 / 16 = 16), NAF to 160 (the encoder
pools 320 -> 160 as the released 1024 -> 512); texture at 320 px, NAF to
320. Camera: camera_angle_x 0.6, the distance inference.py derives for it
(distance_from_fov with grid point (-1, 0, 0) at pixel 0 of 512), mesh
scale 1.

It runs the pipeline's methods with torch.manual_seed(42) and records
(ref.safetensors): the pixels, each stage's global tokens and projected
features, NAF's upsampled features at a few pixels, the samplers' noise
and outputs, the cascade's coords, both decoders and the mesh, and one
forward of each flow. Weights are redrawn (seed + 1) until every hard
decision is at least 1e-4 from its threshold.
"""
import json
import os
import sys
import types

import torch
from safetensors.torch import save_file

src, t2src, nafsrc, out_dir = sys.argv[1:5]
os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_ATTN_BACKEND"] = "xformers"
os.environ["SPARSE_CONV_BACKEND"] = "flex_gemm"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis2_backends  # noqa: E402

trellis2_backends.install(t2src)
trellis2_backends.cpu_only()


def stub_package(name, path):
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m
    return m


# --- NATTEN stand-in ------------------------------------------------------------
def _windows(n, d, k):
    wl, wr = k // 2, k // 2 + (k % 2) - 1
    out = []
    for i in range(n):
        r, ig = i % d, i // d
        L = n // d + 1 - (r + d - n % d) // d
        lead = min(ig, L - 1)
        s = max(lead - wl, 0) + (lead + wr >= L) * (L - wr - lead - 1)
        out.append([(s + t) * d + r for t in range(k)])
    return torch.tensor(out)


def na2d(q, k, v, kernel_size, dilation=(1, 1), stride=1, backend=None, scale=None, **kw):
    assert stride in (1, (1, 1)), stride
    ks = kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size,) * 2
    dl = dilation if isinstance(dilation, (tuple, list)) else (dilation,) * 2
    B, H, W, N, D = q.shape
    scale = scale or D ** -0.5
    ih, iw = _windows(H, dl[0], ks[0]), _windows(W, dl[1], ks[1])
    out = q.new_empty(B, H, W, N, v.shape[-1])
    for y in range(H):
        kk = k[:, ih[y]][:, :, iw]  # (B, k0, W, k1, N, D)
        vv = v[:, ih[y]][:, :, iw]
        s = torch.einsum("bwnd,bawcnd->bwnac", q[:, y], kk) * scale
        a = s.reshape(B, W, N, -1).softmax(-1).reshape(s.shape)
        out[:, y] = torch.einsum("bwnac,bawcne->bwne", a, vv)
    return out


nat = types.ModuleType("natten")
nat.na2d = na2d
sys.modules["natten"] = nat

# --- NAF (valeoai/NAF) ------------------------------------------------------------
sys.path.insert(0, nafsrc)
stub_package("src", os.path.join(nafsrc, "src"))
lay = stub_package("src.layers", os.path.join(nafsrc, "src", "layers"))
stub_package("src.model", os.path.join(nafsrc, "src", "model"))
import src.layers.attentions as naf_attn  # noqa: E402
import src.layers.convolutions as naf_conv  # noqa: E402
import src.layers.rope as naf_rope  # noqa: E402

lay.CrossAttention, lay.encoder, lay.RoPE = naf_attn.CrossAttention, naf_conv.encoder, naf_rope.RoPE
assert naf_attn.NATTEN_RECENT
from src.model.naf import NAF  # noqa: E402

# --- Pixal3D ------------------------------------------------------------------------
P = os.path.join(src, "pixal3d")
sys.path.insert(0, src)
stub_package("pixal3d", P)
stub_package("pixal3d.pipelines", os.path.join(P, "pipelines"))
stub_package("pixal3d.modules", os.path.join(P, "modules"))
stub_package("pixal3d.utils", os.path.join(P, "utils"))
stub_package("pixal3d.trainers", os.path.join(P, "trainers"))
stub_package("pixal3d.trainers.flow_matching", os.path.join(P, "trainers", "flow_matching"))
stub_package("pixal3d.trainers.flow_matching.mixins", os.path.join(P, "trainers", "flow_matching", "mixins"))
rembg = types.ModuleType("pixal3d.pipelines.rembg")
sys.modules["pixal3d.pipelines.rembg"] = rembg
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
from pixal3d import models as PM  # noqa: E402
from pixal3d.modules.sparse import SparseTensor  # noqa: E402
from pixal3d.pipelines import samplers  # noqa: E402
from pixal3d.pipelines.pixal3d_image_to_3d import Pixal3DImageTo3DPipeline  # noqa: E402
from pixal3d.representations import MeshWithVoxel  # noqa: E402
from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjFeatureExtractor  # noqa: E402

os.makedirs(os.path.join(out_dir, "ckpts"), exist_ok=True)
torch.set_grad_enabled(False)

D = 64  # DINO width
FLOW = dict(model_channels=64, cond_channels=D, num_blocks=2, num_heads=2, mlp_ratio=5.3334, pe_mode="rope",
            share_mod=True, initialization="scaled", qk_rms_norm=True, qk_rms_norm_cross=True,
            image_attn_mode="proj")
UNET = dict(model_channels=[16, 16, 16, 8, 8], latent_channels=8, num_blocks=[1, 1, 1, 1, 0],
            block_type=["SparseConvNeXtBlock3d"] * 5, up_block_type=["SparseResBlockC2S3d"] * 4, block_args=[{}] * 5)
CONFIGS = {
    "ss_flow": ("SparseStructureFlowModel", dict(resolution=4, in_channels=8, out_channels=8, **FLOW), "bf16"),
    "ss_dec": ("SparseStructureDecoder", dict(out_channels=1, latent_channels=8, num_res_blocks=1,
                                              channels=[16, 16, 8]), "f16"),
    "shape_flow_lr": ("ElasticSLatFlowModel", dict(resolution=8, in_channels=8, out_channels=8,
                                                   proj_in_channels=2 * D, **FLOW), "bf16"),
    "shape_flow_hr": ("ElasticSLatFlowModel", dict(resolution=16, in_channels=8, out_channels=8,
                                                   proj_in_channels=2 * D, **FLOW), "bf16"),
    "tex_flow": ("ElasticSLatFlowModel", dict(resolution=16, in_channels=16, out_channels=8,
                                              proj_in_channels=2 * D, **FLOW), "bf16"),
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
S1, S2 = 160, 320
COND = {  # inference.py's IMAGE_COND_CONFIGS, scaled down
    "ss": dict(image_size=S1, grid_resolution=4),
    "shape_512": dict(image_size=S1, grid_resolution=SS_RES, use_naf_upsample=True, naf_target_size=S1),
    "shape_1024": dict(image_size=S2, grid_resolution=HR_RES // 16, use_naf_upsample=True, naf_target_size=S1),
    "tex_1024": dict(image_size=S2, grid_resolution=HR_RES // 16, use_naf_upsample=True, naf_target_size=S2),
}
FOV = 0.6
MARGIN = 1e-4


def distance_from_fov(camera_angle_x, mesh_scale=1.0, image_resolution=512, extend_pixel=0):
    """inference.py's distance_from_fov with grid point (-1, 0, 0) at pixel 0."""
    rot = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    gp = torch.tensor([-1.0, 0.0, 0.0]) @ rot.T / mesh_scale / 2
    xw, yw = gp[0].item(), gp[1].item()
    f = float((16.0 / torch.tan(torch.tensor(camera_angle_x / 2.0)) * image_resolution / 32.0).item())
    x_ndc = (0 - extend_pixel) - image_resolution / 2.0
    return f * xw / x_ndc - yw


DIST = distance_from_fov(FOV)
CAM = dict(camera_angle_x=FOV, distance=DIST, mesh_scale=1.0)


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
        m = getattr(PM, cls)(**args).eval()
        randomize(m, gen, torch.bfloat16 if prec == "bf16" else torch.float16)
        ms[key] = m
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
    if cls in ("SparseStructureFlowModel", "ElasticSLatFlowModel"):
        a["dtype"] = "bfloat16"
    else:
        a["use_fp16"] = True
    with open(os.path.join(out_dir, "ckpts", key + ".json"), "w") as f:
        json.dump({"name": cls, "args": a}, f, indent=2)
    save_file(sd, os.path.join(out_dir, "ckpts", key + ".safetensors"))


# --- DINOv3 and NAF -------------------------------------------------------------------
dcfg = DINOv3ViTConfig(hidden_size=D, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                       patch_size=16, num_register_tokens=4, layerscale_value=0.5, rope_theta=100.0, image_size=S1,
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

torch.manual_seed(9)
naf = NAF(dim=32).eval()
with torch.no_grad():
    for n, p in naf.named_parameters():
        if "norm" in n and n.endswith("weight"):
            p.copy_(1 + 0.1 * torch.randn_like(p))
        elif p.dim() == 1:
            p.copy_(0.05 * torch.randn_like(p))
save_file({k: v.contiguous() for k, v in naf.state_dict().items()}, os.path.join(out_dir, "naf.safetensors"))

extractors = {}
for key, cfg in COND.items():
    e = DinoV3ProjFeatureExtractor(ddir, **cfg).eval()
    if not hasattr(e.model, "layer"):
        e.model.layer = e.model.model.layer
    e.naf_model = naf  # _load_naf would fetch valeoai/NAF through torch.hub
    extractors[key] = e

g = torch.Generator().manual_seed(11)
img1, img2 = torch.rand(1, 3, S1, S1, generator=g), torch.rand(1, 3, S2, S2, generator=g)
norm = {k: (torch.randn(8, generator=g) * 0.5, torch.rand(8, generator=g) + 0.5) for k in ("shape", "tex")}
STAGE_IMG = {"ss": img1, "shape_512": img1, "shape_1024": img2, "tex_1024": img2}

# NAF's upsampled features at a few pixels (the projection samples them).
naf_px = {}
for key, img, tgt in (("lr", img1, S1), ("hr", img2, S1), ("tex", img2, S2)):
    e = extractors["tex_1024" if key == "tex" else ("shape_512" if key == "lr" else "shape_1024")]
    z = e.extract_features(e.transform(img.clone()))
    h = img.shape[-1] // 16
    lrf = z[:, 5:].reshape(1, h, h, -1).permute(0, 3, 1, 2)
    hr = naf(img.clone(), lrf, (tgt, tgt))
    gp = torch.Generator().manual_seed(3)
    idx = torch.cat([torch.tensor([0, tgt - 1, tgt * tgt - 1]), torch.randint(0, tgt * tgt, (29,), generator=gp)])
    naf_px[key] = (idx.int(), hr.reshape(1, hr.shape[1], -1)[0, :, idx].T.contiguous())


def margins(rec):
    out = {"ss": rec["ss.logits"].abs().min().item()}
    out["subdiv"] = min(t.abs().min().item() for t in rec["subdiv_logits"] + rec["cas_sub_logits"])
    h = rec["sdec.feats"]
    out["intersect"] = h[:, 3:6].abs().min().item()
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
    # The cascade's rounding: distance of (c + 0.5) / lr * (g - 1) from a half.
    up = rec["cas.up_coords"][:, 1:].float()
    q = (up + 0.5) / LR_RES * (HR_RES // 16 - 1)
    out["round"] = ((q - q.floor()) - 0.5).abs().min().item()
    return out


def make_pipe(ms):
    return Pixal3DImageTo3DPipeline(
        models={
            "sparse_structure_flow_model": ms["ss_flow"], "sparse_structure_decoder": ms["ss_dec"],
            "shape_slat_flow_model_512": ms.get("shape_flow_lr"), "shape_slat_flow_model_1024": ms.get("shape_flow_hr"),
            "shape_slat_decoder": ms.get("shape_dec"), "tex_slat_flow_model_1024": ms.get("tex_flow"),
            "tex_slat_decoder": ms.get("tex_dec"),
        },
        sparse_structure_sampler=samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5),
        shape_slat_sampler=samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5),
        tex_slat_sampler=samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5),
        sparse_structure_sampler_params=SAMPLERS["sparse_structure_sampler"],
        shape_slat_sampler_params=SAMPLERS["shape_slat_sampler"],
        tex_slat_sampler_params=SAMPLERS["tex_slat_sampler"],
        shape_slat_normalization={"mean": norm["shape"][0].tolist(), "std": norm["shape"][1].tolist()},
        tex_slat_normalization={"mean": norm["tex"][0].tolist(), "std": norm["tex"][1].tolist()},
        image_cond_model_ss=extractors["ss"], image_cond_model_shape_512=extractors["shape_512"],
        image_cond_model_shape_1024=extractors["shape_1024"], image_cond_model_tex_1024=extractors["tex_1024"],
        rembg_model=None, low_vram=False,
    )


def run(seed, ss_bias=None):
    ms = build(seed)
    if ss_bias is not None:
        ms["ss_dec"].out_layer[2].bias.fill_(ss_bias)
    pipe = make_pipe(ms)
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

    torch.randn = rec_randn
    try:
        torch.manual_seed(42)
        cam = CAM
        # ---- Stage 1: sparse structure (proj) ----
        cond_ss = pipe.get_proj_cond_ss(img1.clone(), **cam)
        coords = pipe.sample_sparse_structure(cond_ss, SS_RES, 1, {})
        rec["ss.noise"] = noises[-1]
        print(f"  ss coords {coords.shape[0]}", file=sys.stderr)
        # ---- Stage 2: LR shape (proj) ----
        cond_lr = pipe.get_proj_cond_shape(extractors["shape_512"], img1.clone(), coords, **cam)
        lr_slat = pipe.sample_shape_slat(cond_lr, ms["shape_flow_lr"], coords, {})
        rec["cas.noise_lr"] = noises[-1]
        rec["cas.slat_lr"] = lr_slat.feats.clone()
        # ---- Stage 3a: upsample and quantise as run() does ----
        n_sub0 = len(sub_logits)
        hr_coords = ms["shape_dec"].upsample(lr_slat, upsample_times=4)
        rec["cas_sub_logits"] = sub_logits[n_sub0:]
        del sub_logits[n_sub0:]
        rec["cas.up_coords"] = hr_coords.clone()
        actual = HR_RES
        while True:
            grid_res = actual // 16
            quant = torch.cat([hr_coords[:, :1],
                               ((hr_coords[:, 1:] + 0.5) / LR_RES * (grid_res - 1)).round().int()], dim=1)
            hr_unique = quant.unique(dim=0)
            if hr_unique.shape[0] < 49152 or actual == 1024:
                break
            actual -= 128
        # ---- Stage 3b: HR shape (proj) ----
        cond_hr = pipe.get_proj_cond_shape(extractors["shape_1024"], img2.clone(), hr_unique, **cam,
                                           grid_resolution_override=actual // 16)
        shape_slat = pipe.sample_shape_slat(cond_hr, ms["shape_flow_hr"], hr_unique, {})
        rec["cas.noise_hr"] = noises[-1]
        # ---- Stage 4: texture (proj) ----
        cond_tex = pipe.get_proj_cond_shape(extractors["tex_1024"], img2.clone(), shape_slat.coords, **cam,
                                            grid_resolution_override=actual // 16)
        tex_slat = pipe.sample_tex_slat(cond_tex, ms["tex_flow"], shape_slat, {})
        rec["tex.noise"] = noises[-1]
        # ---- Stage 5: decode ----
        meshes, subs = pipe.decode_shape_slat(shape_slat, actual)
        rec["subdiv_logits"] = list(sub_logits)
        tex_voxels = pipe.decode_tex_slat(tex_slat, subs)
    finally:
        torch.randn = randn
        for h in hooks:
            h.remove()
    m = margins(rec)
    print(f"seed {seed}: margins {m}", file=sys.stderr)
    return ms, pipe, rec, dict(cond_ss=cond_ss, cond_lr=cond_lr, cond_hr=cond_hr, cond_tex=cond_tex, coords=coords,
                              shape_slat=shape_slat, res=actual, tex_slat=tex_slat, mesh=meshes[0],
                              tex=tex_voxels, subs=subs), m


def pick_ss_bias(seed):
    """The occupancy bias that leaves about 25 of the 8^3 pooled voxels."""
    ms = build(seed)
    pipe = make_pipe(ms)
    torch.manual_seed(42)
    cond = pipe.get_proj_cond_ss(img1.clone(), **CAM)
    got = {}
    h = ms["ss_dec"].register_forward_hook(lambda m, i, o: got.setdefault("l", o.clone()))
    pipe.sample_sparse_structure(cond, SS_RES, 1, {})
    h.remove()
    pooled = torch.nn.functional.max_pool3d(got["l"], 2, 2, 0).flatten().sort(descending=True).values
    return -float(pooled[24] + pooled[25]) / 2


seed = 1
while True:
    ms, pipe, rec, out, m = run(seed, pick_ss_bias(seed))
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
        "default_pipeline_type": "1536_cascade",
    },
}
with open(os.path.join(out_dir, "pipeline.json"), "w") as f:
    json.dump(pj, f, indent=4)

# --- single forwards ---------------------------------------------------------------
g = torch.Generator().manual_seed(5)
x = torch.randn(1, 8, 4, 4, 4, generator=g)
pr = torch.randn(1, 64, D, generator=g)
rec["ssflow.x"], rec["ssflow.proj"] = x, pr
rec["ssflow.out"] = ms["ss_flow"](x, torch.tensor([600.0]), {"global": out["cond_ss"]["cond"]["global"], "proj": pr})
c = out["coords"]
xs = torch.randn(c.shape[0], 8, generator=g)
ps = torch.randn(c.shape[0], 2 * D, generator=g)
rec["slatflow.x"], rec["slatflow.proj"] = xs, ps
rec["slatflow.out"] = ms["shape_flow_lr"](SparseTensor(xs, c), torch.tensor([637.5]),
                                          {"global": out["cond_lr"]["cond"]["global"],
                                           "proj": SparseTensor(ps, c)}).feats
hc = out["shape_slat"].coords
xt = torch.randn(hc.shape[0], 8, generator=g)
cc = torch.randn(hc.shape[0], 8, generator=g)
rec["texflow.x"], rec["texflow.cond"] = xt, cc
rec["texflow.out"] = ms["tex_flow"](SparseTensor(xt, hc), torch.tensor([250.0]), out["cond_tex"]["cond"],
                                    concat_cond=SparseTensor(cc, hc)).feats

# --- mesh --------------------------------------------------------------------------
mesh = out["mesh"]
tex = out["tex"][0]
mv = MeshWithVoxel(mesh.vertices, mesh.faces, origin=[-0.5, -0.5, -0.5], voxel_size=1 / out["res"],
                   coords=tex.coords[:, 1:], attrs=tex.feats, voxel_shape=torch.Size([*tex.shape, *tex.spatial_shape]),
                   layout=pipe.pbr_attr_layout)
rec["mesh.attrs"] = mv.query_vertex_attrs()
rec["mesh.vertices"], rec["mesh.faces"] = mesh.vertices, mesh.faces

rec["img.s1"], rec["img.s2"] = img1, img2
for k, name in (("cond_ss", "ss"), ("cond_lr", "lr"), ("cond_hr", "hr"), ("cond_tex", "tex")):
    cnd = out[k]["cond"]
    rec[f"cond.{name}.global"] = cnd["global"]
    pj_ = cnd["proj"]
    rec[f"cond.{name}.proj"] = pj_.feats if hasattr(pj_, "feats") else pj_
for k, (idx, v) in naf_px.items():
    rec[f"naf.{k}.idx"], rec[f"naf.{k}.val"] = idx, v
rec["ss.coords"] = out["coords"]
rec["cas.coords_hr"] = out["shape_slat"].coords
rec["cas.slat"] = out["shape_slat"].feats
rec["tex.slat"] = out["tex_slat"].feats
rec["tdec.coords"] = tex.coords
rec["tex.attrs"] = tex.feats
rec["sdec.coords"] = rec.pop("sdec.feats_coords")
rec.pop("tdec.feats_coords", None)
rec.pop("cas_sub_logits")
rec.pop("subdiv_logits")
rec["meta.res"] = torch.tensor([out["res"]], dtype=torch.int32)
rec["meta.camera"] = torch.tensor([FOV, DIST, 1.0], dtype=torch.float64).float()
rec["meta.margins"] = torch.tensor([m["ss"], m["subdiv"], m["intersect"], m["split"], m["round"]])
rec["meta.seed"] = torch.tensor([seed], dtype=torch.int32)
save = {}
for k, v in rec.items():
    v = v.detach().contiguous()
    save[k] = v.int() if v.dtype in (torch.int64, torch.int32) else (v if v.dtype == torch.uint8 else v.float())
save_file(save, os.path.join(out_dir, "ref.safetensors"))
print(f"seed {seed}; ss voxels {out['coords'].shape[0]}, cascade up {rec['cas.up_coords'].shape[0]}, "
      f"hr {hc.shape[0]}, final {tex.coords.shape[0]} at {out['res']}; mesh {mesh.vertices.shape[0]} v "
      f"{mesh.faces.shape[0]} f; distance {DIST!r}", file=sys.stderr)

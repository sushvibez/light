#!/usr/bin/env python3
"""Real-weight TRELLIS.2 reference for diffusion/trellis2_real_test.go:
microsoft/TRELLIS.2's own Trellis2ImageTo3DPipeline (from_pretrained on
microsoft/TRELLIS.2-4B, 16 GB; its sparse-structure decoder comes from
microsoft/TRELLIS-image-large, 0.1 GB; DINOv3 ViT-L/16
facebook/dinov3-vitl16-pretrain-lvd1689m, 1.2 GB, gated: accept its licence
on the Hub with HF_TOKEN's account) on CUDA, in the dtypes the checkpoints
are stored in (BF16 flows, F16 decoders), with the official compiled
backends (FlexGEMM, o-voxel, CuMesh, flash-attn).

    python -I scripts/verify/ref_trellis2_real.py <out_dir>

Run it in the Python environment TRELLIS.2's setup.sh builds
(". ./setup.sh --basic --flash-attn --nvdiffrast --cumesh --o-voxel
--flexgemm" in the checkout; the driver does not build it). The pipeline's
methods are called as run() calls them, with torch.manual_seed(SEED), and
every torch.randn is recorded so that Light replays the same noise.

Environment:
  TRELLIS2_CODE   a TRELLIS.2 checkout (default: cloned at COMMIT below
                  under $LIGHT_SRC)
  TRELLIS2_REPO   the weights repo or folder (microsoft/TRELLIS.2-4B)
  TRELLIS2_IMAGE  the input: an RGBA image with the object cut out
                  (default: the checkout's assets/example_image/T.png). An
                  image without alpha needs briaai/RMBG-2.0 (gated) for the
                  background; with alpha the background remover is stubbed
                  and never downloaded.
  TRELLIS2_TYPE   the pipeline type (default 1024_cascade; 512 is cheaper)
  STEPS           steps of all three samplers (default: pipeline.json's 12)
  SEED            default 42

Writes <out_dir>/input.png (the preprocessed crop the encoder sees) and
ref.safetensors:
  cond_lr, cond_hr          get_cond's tokens (1, 1029, 1024) at 512 and
                            1024 pixels (cond_hr = cond_lr for type 512)
  ss.noise, ss.latent       the sparse-structure noise and sampled latent
                            (1, 8, 16, 16, 16)
  ss.logits                 the decoder's occupancy logits (1, 1, 64, 64, 64)
  ss.coords                 the occupied voxels (N, 4) int32
  cas.noise_lr, cas.slat_lr the cascade's LR noise and LR latent
  cas.up_coords             the shape decoder's upsampled voxels (cascade)
  cas.noise_hr, cas.coords_hr, cas.slat   the (HR) shape pass: noise,
                            voxels, latent (un-normalised); for type 512 /
                            1024 the single shape pass
  tex.noise, tex.slat       the texture pass
  sdec.coords, tdec.coords  the decoders' final voxels
  tex.attrs                 the PBR voxels (base colour, metallic,
                            roughness, alpha) after *0.5+0.5
and ref.json: repo, type, res, steps per sampler, mesh vertex / face counts
(before fill_holes), voxel counts, seconds per stage, peak memory.
"""
import json, os, sys, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import port_real_common as c  # noqa: E402

COMMIT = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"
out_dir = sys.argv[1]
src = c.checkout("TRELLIS2", "https://github.com/microsoft/TRELLIS.2", COMMIT)
repo = os.environ.get("TRELLIS2_REPO", "microsoft/TRELLIS.2-4B")
TYPE = os.environ.get("TRELLIS2_TYPE", "1024_cascade")
img = Image.open(os.environ.get("TRELLIS2_IMAGE") or os.path.join(src, "assets", "example_image", "T.png"))
has_alpha = img.mode == "RGBA" and not np.all(np.array(img)[:, :, 3] == 255)
sys.path.insert(0, src)
if has_alpha:
    # The background remover (gated RMBG-2.0) is loaded by from_pretrained
    # but used only for images without alpha.
    rb = types.ModuleType("trellis2.pipelines.rembg")
    rb.BiRefNet = lambda **k: None
    sys.modules["trellis2.pipelines.rembg"] = rb

from trellis2.pipelines import Trellis2ImageTo3DPipeline  # noqa: E402

torch.set_grad_enabled(False)
t0 = time.time()
pipe = Trellis2ImageTo3DPipeline.from_pretrained(repo)
pipe.low_vram = False
pipe.cuda()
load_s = time.time() - t0
ext = pipe.image_cond_model
if hasattr(ext, "model") and not hasattr(ext.model, "layer") and hasattr(getattr(ext.model, "model", None), "layer"):
    ext.model.layer = ext.model.model.layer  # transformers 5 keeps DINOv3's layers under .model
STEPS = os.environ.get("STEPS")
params = {"steps": int(STEPS)} if STEPS else {}

rec, noises, stages = {}, [], {}
randn = torch.randn


def rec_randn(*a, **k):
    t = randn(*a, **k)
    noises.append(t.detach().float().cpu().clone())
    return t


def hook(name):
    def f(mod, inp, out):
        rec[name] = (out.feats if hasattr(out, "feats") else out).detach().float().cpu().clone()
        if hasattr(out, "coords"):
            rec[name + "_coords"] = out.coords.detach().int().cpu().clone()
    return f


ss_dec = pipe.models["sparse_structure_decoder"]
shape_dec, tex_dec = pipe.models["shape_slat_decoder"], pipe.models["tex_slat_decoder"]
hooks = [ss_dec.register_forward_hook(hook("ss.logits")),
         ss_dec.register_forward_pre_hook(lambda m, a: rec.__setitem__("ss.latent", a[0].detach().float().cpu().clone())),
         shape_dec.output_layer.register_forward_hook(hook("sdec.out"))]
up = shape_dec.upsample


def upsample(x, upsample_times):
    rec["cas.slat_lr"] = x.feats.detach().float().cpu().clone()
    cc = up(x, upsample_times)
    rec["cas.up_coords"] = cc.detach().int().cpu().clone()
    return cc


shape_dec.upsample = upsample


def stage(name, f):
    c.sync()
    t = time.time()
    out = f()
    c.sync()
    stages[name] = time.time() - t
    print(f"{name}: {stages[name]:.1f} s, peak {c.peak():.1f} GiB", flush=True)
    return out


torch.randn = rec_randn
try:
    t_all = time.time()
    crop = pipe.preprocess_image(img)
    torch.manual_seed(c.SEED)
    cond_lr = stage("cond_lr", lambda: pipe.get_cond([crop], 512))
    cond_hr = stage("cond_hr", lambda: pipe.get_cond([crop], 1024)) if TYPE != "512" else cond_lr
    ss_res = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}[TYPE]
    coords = stage("sparse_structure", lambda: pipe.sample_sparse_structure(cond_lr, ss_res, 1, params))
    rec["ss.noise"] = noises[-1]
    if TYPE.endswith("cascade"):
        hr = 1024 if TYPE == "1024_cascade" else 1536
        shape_slat, res = stage("shape", lambda: pipe.sample_shape_slat_cascade(
            cond_lr, cond_hr, pipe.models["shape_slat_flow_model_512"], pipe.models["shape_slat_flow_model_1024"],
            512, hr, coords, params, 49152))
        rec["cas.noise_lr"], rec["cas.noise_hr"] = noises[-2], noises[-1]
        tex_flow, tcond = pipe.models["tex_slat_flow_model_1024"], cond_hr
    else:
        res = int(TYPE)
        cnd = cond_lr if TYPE == "512" else cond_hr
        shape_slat = stage("shape", lambda: pipe.sample_shape_slat(
            cnd, pipe.models[f"shape_slat_flow_model_{TYPE}"], coords, params))
        rec["cas.noise_hr"] = noises[-1]
        tex_flow, tcond = pipe.models[f"tex_slat_flow_model_{TYPE}"], cnd
    tex_slat = stage("texture", lambda: pipe.sample_tex_slat(tcond, tex_flow, shape_slat, params))
    rec["tex.noise"] = noises[-1]
    meshes, subs = stage("decode_shape", lambda: pipe.decode_shape_slat(shape_slat, res))
    tex = stage("decode_tex", lambda: pipe.decode_tex_slat(tex_slat, subs))[0]
    total_s = time.time() - t_all
finally:
    torch.randn = randn
    shape_dec.upsample = up
    for h in hooks:
        h.remove()

os.makedirs(out_dir, exist_ok=True)
crop.save(os.path.join(out_dir, "input.png"))
mesh = meshes[0]
rec["cond_lr"], rec["cond_hr"] = cond_lr["cond"].float().cpu(), cond_hr["cond"].float().cpu()
rec["ss.coords"] = coords.int().cpu()
rec["cas.coords_hr"] = shape_slat.coords.int().cpu()
rec["cas.slat"] = shape_slat.feats.float().cpu()
rec["tex.slat"] = tex_slat.feats.float().cpu()
rec["sdec.coords"] = rec.pop("sdec.out_coords")
rec.pop("sdec.out", None)
rec["tdec.coords"] = tex.coords.int().cpu()
rec["tex.attrs"] = tex.feats.float().cpu()
rec["mesh.vertices"] = mesh.vertices.float().cpu()
sp = pipe.sparse_structure_sampler_params
meta = dict(model="trellis2", repo=repo, type=TYPE, res=int(res), seed=c.SEED, prompt="", width=crop.width, height=crop.height,
            steps=int(STEPS or sp["steps"]), ss_steps=int(STEPS or sp["steps"]),
            shape_steps=int(STEPS or pipe.shape_slat_sampler_params["steps"]),
            tex_steps=int(STEPS or pipe.tex_slat_sampler_params["steps"]),
            mesh_vertices=int(mesh.vertices.shape[0]), mesh_faces=int(mesh.faces.shape[0]),
            ss_voxels=int(coords.shape[0]), hr_voxels=int(shape_slat.coords.shape[0]), pbr_voxels=int(tex.coords.shape[0]),
            stage_s=stages, generate_s=total_s, load_s=load_s, peak_gib=c.peak())
print(f"type {TYPE}, res {res}: ss {coords.shape[0]} voxels, hr {shape_slat.coords.shape[0]}, pbr {tex.coords.shape[0]}, "
      f"mesh {mesh.vertices.shape[0]} v / {mesh.faces.shape[0]} f", flush=True)
c.save(out_dir, rec, meta)

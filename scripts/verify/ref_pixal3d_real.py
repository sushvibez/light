#!/usr/bin/env python3
"""Real-weight Pixal3D reference for diffusion/pixal3d_real_test.go:
TencentARC/Pixal3D's own inference.py (init_pipeline, distance_from_fov
and Pixal3DImageTo3DPipeline.run, as `inference.py --fov <fov>` runs it)
on TencentARC/Pixal3D (pipeline.json and ckpts/, the four proj-mode flows
cast to BF16 by their configs, F16 decoders), DINOv3 ViT-L/16
camenduru/dinov3-vitl16-pretrain-lvd1689m (inference.py's
IMAGE_COND_CONFIGS) and NAF's naf_release.pth, on CUDA.

    python -I scripts/verify/ref_pixal3d_real.py <out_dir>

The compiled libraries are replaced by scripts/verify/trellis2_backends.py's
stand-ins with fast=True (FlexGEMM's submanifold convolution and
grid_sample_3d, o_voxel's hashmap: the same arithmetic, vectorised on the
GPU; the xformers sparse attention as per-sequence SDPA), NATTEN by na2d
below (plain PyTorch neighbourhood attention from NATTEN's reference mask,
as in ref_pixal3d.py), ATTN_BACKEND=sdpa; CuMesh's Mesh.fill_holes (run by
decode_latent) is skipped, so the mesh counts are before hole filling.
NAF is built from its checkout and naf_release.pth as its hubconf.py does
(torch.hub would fetch the same two).

Environment:
  PIXAL3D_CODE, TRELLIS2_CODE, NAF_CODE   checkouts (default: cloned at
                  the commits below under $LIGHT_SRC)
  PIXAL3D_REPO    the weights repo or folder (TencentARC/Pixal3D)
  PIXAL3D_NAF     naf_release.pth (default: downloaded from NAF's release)
  PIXAL3D_IMAGE   the input (default: the first of the checkout's
                  assets/images with a transparent background, so that
                  the gated briaai/RMBG-2.0 is not needed; it is stubbed)
  PIXAL3D_FOV     inference.py --fov (default 0.8575560450553894, the
                  pipeline's default camera_angle_x); MoGe-2 is not used
  PIXAL3D_TYPE    1024_cascade (default) or 1536_cascade (inference.py
                  --resolution)
  TEACH_STEPS     the sampler steps whose flow calls are recorded for the
                  teacher-forced comparison (default 0,6)
  SEED            default 42

Writes <out_dir>/input.png (the preprocessed crop) and ref.safetensors:
  px.512, px.1024             the encoders' input pixels (1, 3, S, S)
  cond.<s>.global, .proj      the four stages' conditioning (s = ss, lr,
                              hr, tex): (1, 5, 1024) and (1, 16^3, 1024)
                              for ss, (N, 2048) per voxel otherwise
  naf.<s>.idx, .val           NAF's upsampled features at a few pixels
  ss.noise, ss.latent, ss.logits, ss.coords   the sparse structure
  cas.noise_lr, cas.slat_lr   the LR shape pass (un-normalised latent)
  cas.up_coords               the shape decoder's upsampling of it
  cas.noise_hr, cas.coords_hr, cas.slat   the HR pass (run()'s quantised
                              voxels; latent un-normalised)
  tex.noise, tex.slat         the texture pass (un-normalised)
  teach.<f>.<k>.x / .t / .v / .v_neg / .concat   the flow f's (ss, lr,
                              hr, tex) calls at step k: input, timestep
                              (x1000), output with the conditioning and
                              (inside the guidance interval) with zeros,
                              the texture flow's concat_cond
  sdec.coords, tdec.coords, tex.attrs   the decoders (PBR after *0.5+0.5)
and ref.json (camera, resolution, voxel and mesh counts, seconds per stage,
peak memory) and ref.ply (the mesh with base-colour vertex colours, in
inference.py's GLB orientation).
"""
import glob, importlib.machinery, json, os, sys, time, types

os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_ATTN_BACKEND"] = "xformers"
os.environ["SPARSE_CONV_BACKEND"] = "flex_gemm"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import port_real_common as c  # noqa: E402
import trellis2_backends  # noqa: E402

COMMIT = "f7cf38429b0bd264f1995f0f8743a88b1c728b94"
T2COMMIT = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"
NAFCOMMIT = "37f2dfc180f2de53d98bd601109c0da0dd6b0f43"
NAF_URL = "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth"
out_dir = sys.argv[1]
src = c.checkout("Pixal3D", "https://github.com/TencentARC/Pixal3D", COMMIT)
t2src = c.checkout("TRELLIS2", "https://github.com/microsoft/TRELLIS.2", T2COMMIT)
nafsrc = c.checkout("NAF", "https://github.com/valeoai/NAF", NAFCOMMIT)
repo = os.environ.get("PIXAL3D_REPO", "TencentARC/Pixal3D")
TYPE = os.environ.get("PIXAL3D_TYPE", "1024_cascade")
FOV = float(os.environ.get("PIXAL3D_FOV", "0.8575560450553894"))
TEACH = {int(s) for s in os.environ.get("TEACH_STEPS", "0,6").split(",")}

trellis2_backends.install(t2src, fast=True)


def stub_package(name, path):
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m
    return m


# --- NATTEN stand-in (ref_pixal3d.py's, on the tensors' device) ----------------------
def _windows(n, d, k, dev):
    wl, wr = k // 2, k // 2 + (k % 2) - 1
    out = []
    for i in range(n):
        r, ig = i % d, i // d
        L = n // d + 1 - (r + d - n % d) // d
        lead = min(ig, L - 1)
        s = max(lead - wl, 0) + (lead + wr >= L) * (L - wr - lead - 1)
        out.append([(s + t) * d + r for t in range(k)])
    return torch.tensor(out, device=dev)


def na2d(q, k, v, kernel_size, dilation=(1, 1), stride=1, backend=None, scale=None, **kw):
    assert stride in (1, (1, 1)), stride
    ks = kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size,) * 2
    dl = dilation if isinstance(dilation, (tuple, list)) else (dilation,) * 2
    B, H, W, N, D = q.shape
    scale = scale or D ** -0.5
    ih, iw = _windows(H, dl[0], ks[0], q.device), _windows(W, dl[1], ks[1], q.device)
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


def give_specs():
    """Specs for the stand-in modules: transformers' package probe
    (importlib.util.find_spec) refuses modules without one."""
    for name, m in list(sys.modules.items()):
        if isinstance(m, types.ModuleType) and getattr(m, "__spec__", None) is None and not hasattr(m, "__file__"):
            m.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=hasattr(m, "__path__"))


give_specs()

# --- NAF ------------------------------------------------------------------------------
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

naf_path = os.environ.get("PIXAL3D_NAF")
if not naf_path:
    naf_path = os.path.join(out_dir, "_naf", "naf_release.pth")
    if not os.path.exists(naf_path):
        os.makedirs(os.path.dirname(naf_path), exist_ok=True)
        torch.hub.download_url_to_file(NAF_URL, naf_path)

# --- Pixal3D --------------------------------------------------------------------------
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
rembg.BiRefNet = lambda **k: None  # loaded by from_pretrained, used only for images without alpha
sys.modules["pixal3d.pipelines.rembg"] = rembg
give_specs()

from pixal3d.pipelines import pixal3d_image_to_3d as P3  # noqa: E402
from pixal3d.representations import Mesh, MeshWithVoxel  # noqa: E402
from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj as icp  # noqa: E402

sys.modules["pixal3d.pipelines"].Pixal3DImageTo3DPipeline = P3.Pixal3DImageTo3DPipeline
sys.path.insert(0, src)
import inference as INF  # noqa: E402  (the release's script: init_pipeline, distance_from_fov, IMAGE_COND_CONFIGS)


def _load_naf(self):
    """hubconf.naf(pretrained=True) without torch.hub: NAF() and the release weights."""
    if self.naf_model is None:
        dev = next(self.model.parameters()).device
        m = NAF().to(dev)
        m.load_state_dict(torch.load(naf_path, map_location=dev, weights_only=True))
        self.naf_model = m.eval().requires_grad_(False)


icp.DinoV3ProjFeatureExtractor._load_naf = _load_naf
fill_holes_calls = []
Mesh.fill_holes = lambda self, *a, **k: fill_holes_calls.append(1)  # CuMesh; Light's own is tested on its own

# The input: a transparent-background example.
img_path = os.environ.get("PIXAL3D_IMAGE")
if not img_path:
    for f in sorted(glob.glob(os.path.join(src, "assets", "images", "*"))):
        im = Image.open(f)
        if im.mode == "RGBA" and not np.all(np.array(im)[:, :, 3] == 255):
            img_path = f
            break
    if not img_path:
        raise SystemExit("no example image with alpha: set PIXAL3D_IMAGE")
print("image:", img_path, flush=True)
img = Image.open(img_path)
assert img.mode == "RGBA" and not np.all(np.array(img)[:, :, 3] == 255), "the image needs a transparent background"

torch.set_grad_enabled(False)
t0 = time.time()
pipe = INF.init_pipeline(repo, low_vram=False)
for attr in ("image_cond_model_ss", "image_cond_model_shape_512", "image_cond_model_shape_1024", "image_cond_model_tex_1024"):
    m = getattr(pipe, attr).model
    if not hasattr(m, "layer") and hasattr(getattr(m, "model", None), "layer"):
        m.layer = m.model.layer  # transformers 5 keeps DINOv3's layers under .model
c.sync()
load_s = time.time() - t0

crop = pipe.preprocess_image(img)
cam_angle = FOV
distance = INF.distance_from_fov(FOV, torch.tensor([-1.0, 0.0, 0.0]), torch.tensor([0, 511]), 1.0, 512)["distance_from_x"]
camera = {"camera_angle_x": cam_angle, "distance": distance, "mesh_scale": 1.0}
print(f"camera: fov {FOV}, distance {distance!r}", flush=True)

rec, noises, stages = {}, [], {}
randn = torch.randn


def rec_randn(*a, **k):
    t = randn(*a, **k)
    noises.append(t.detach().float().cpu().clone())
    return t


def feats(z):
    return (z.feats if hasattr(z, "feats") else z).detach().float().cpu().clone()


# The conditioning of each stage, in run()'s order.
cond_names = iter(["lr", "hr", "tex"])
orig_ss, orig_shape = pipe.get_proj_cond_ss, pipe.get_proj_cond_shape


def get_proj_cond_ss(*a, **k):
    out = orig_ss(*a, **k)
    rec["cond.ss.global"], rec["cond.ss.proj"] = feats(out["cond"]["global"]), feats(out["cond"]["proj"])
    return out


def get_proj_cond_shape(*a, **k):
    out = orig_shape(*a, **k)
    n = next(cond_names)
    rec[f"cond.{n}.global"], rec[f"cond.{n}.proj"] = feats(out["cond"]["global"]), feats(out["cond"]["proj"])
    return out


pipe.get_proj_cond_ss, pipe.get_proj_cond_shape = get_proj_cond_ss, get_proj_cond_shape

# NAF's output at a few pixels, per extractor.
naf_keys = {"image_cond_model_shape_512": "lr", "image_cond_model_shape_1024": "hr", "image_cond_model_tex_1024": "tex"}
hooks = []
for attr, key in naf_keys.items():
    def naf_hook(mod, inp, out, key=key):
        tgt = out.shape[-1]
        gp = torch.Generator().manual_seed(3)
        idx = torch.cat([torch.tensor([0, tgt - 1, tgt * tgt - 1]), torch.randint(0, tgt * tgt, (29,), generator=gp)])
        rec[f"naf.{key}.idx"] = idx.int()
        rec[f"naf.{key}.val"] = out.reshape(1, out.shape[1], -1)[0, :, idx.to(out.device)].T.float().cpu().contiguous()
    hooks.append(getattr(pipe, attr).naf_model.register_forward_hook(naf_hook))

# The flows' calls at the teacher steps.
flow_names = {"sparse_structure_flow_model": "ss", "shape_slat_flow_model_512": "lr",
              "shape_slat_flow_model_1024": "hr", "tex_slat_flow_model_1024": "tex"}
for mk, name in flow_names.items():
    ts = []

    def teach(mod, args, kwargs, out, name=name, ts=ts):
        x, t, cond = args[0], args[1], (args[2] if len(args) > 2 else kwargs["cond"])
        tv = float(t[0])
        if tv not in ts:
            ts.append(tv)
        k = ts.index(tv)
        if k not in TEACH:
            return
        pos = bool(feats(cond["global"]).abs().sum() > 0)
        p = f"teach.{name}.{k}"
        rec[p + ".x"], rec[p + ".t"] = feats(x), t.float().cpu()
        rec[p + (".v" if pos else ".v_neg")] = feats(out)
        if pos and kwargs.get("concat_cond") is not None:
            rec[p + ".concat"] = feats(kwargs["concat_cond"])
    hooks.append(pipe.models[mk].register_forward_hook(teach, with_kwargs=True))

ss_dec = pipe.models["sparse_structure_decoder"]
shape_dec, tex_dec = pipe.models["shape_slat_decoder"], pipe.models["tex_slat_decoder"]
hooks.append(ss_dec.register_forward_hook(lambda m, i, o: rec.__setitem__("ss.logits", feats(o))))
hooks.append(ss_dec.register_forward_pre_hook(lambda m, a: rec.__setitem__("ss.latent", feats(a[0]))))


def out_hook(mod, inp, out):
    rec["sdec.coords"] = out.coords.detach().int().cpu().clone()


hooks.append(shape_dec.output_layer.register_forward_hook(out_hook))
up = shape_dec.upsample


def upsample(x, upsample_times):
    rec["cas.slat_lr"], rec["ss.coords"] = feats(x), x.coords.int().cpu()
    cc = up(x, upsample_times)
    rec["cas.up_coords"] = cc.detach().int().cpu().clone()
    return cc


shape_dec.upsample = upsample

# Stage timings: wrap the samplers and decoders.
def timed(name, f):
    def g(*a, **k):
        c.sync()
        t = time.time()
        out = f(*a, **k)
        c.sync()
        stages[name] = stages.get(name, 0) + time.time() - t
        print(f"{name}: {stages[name]:.1f} s, peak {c.peak():.1f} GiB", flush=True)
        return out
    return g


pipe.sample_sparse_structure = timed("sparse_structure", pipe.sample_sparse_structure)
pipe.sample_shape_slat = timed("shape_lr", pipe.sample_shape_slat)
pipe.sample_tex_slat = timed("texture", pipe.sample_tex_slat)
pipe.decode_shape_slat = timed("decode_shape", pipe.decode_shape_slat)
pipe.decode_tex_slat = timed("decode_tex", pipe.decode_tex_slat)
shape_counts = {}
orig_dss = pipe.decode_shape_slat


def decode_shape_slat(*a, **k):
    meshes, subs = orig_dss(*a, **k)
    shape_counts.update(v=int(meshes[0].vertices.shape[0]), f=int(meshes[0].faces.shape[0]))
    return meshes, subs


pipe.decode_shape_slat = decode_shape_slat
orig_dts = pipe.decode_tex_slat


def decode_tex_slat(*a, **k):
    tex = orig_dts(*a, **k)
    rec["tdec.coords"], rec["tex.attrs"] = tex.coords.int().cpu(), feats(tex)
    return tex


pipe.decode_tex_slat = decode_tex_slat

# The encoders' pixels, as DinoV3ProjFeatureExtractor.forward makes them from the PIL crop.
for S in (512, 1024):
    a = np.array(crop.resize((S, S), Image.LANCZOS).convert("RGB")).astype(np.float32) / 255
    rec[f"px.{S}"] = torch.from_numpy(a).permute(2, 0, 1)[None].contiguous()

torch.randn = rec_randn
try:
    c.sync()
    t_all = time.time()
    meshes, (shape_slat, tex_slat, res) = pipe.run(
        crop, camera_params=camera, seed=c.SEED, preprocess_image=False, return_latent=True,
        pipeline_type=TYPE, max_num_tokens=49152)
    c.sync()
    total_s = time.time() - t_all
finally:
    torch.randn = randn
    shape_dec.upsample = up
    for h in hooks:
        h.remove()

assert len(noises) == 4, f"{len(noises)} torch.randn calls, want 4"
rec["ss.noise"], rec["cas.noise_lr"], rec["cas.noise_hr"], rec["tex.noise"] = noises
rec["cas.coords_hr"] = shape_slat.coords.int().cpu()
rec["cas.slat"], rec["tex.slat"] = feats(shape_slat), feats(tex_slat)
stages["shape_hr"] = total_s - sum(stages.values())  # run() samples the HR pass inline; this also holds the encoders
mesh = meshes[0]
os.makedirs(out_dir, exist_ok=True)
crop.save(os.path.join(out_dir, "input.png"))
try:
    import trimesh
    v = mesh.vertices.float().cpu().numpy()
    col = mesh.query_vertex_attrs()[:, 0:3].clamp(0, 1).float().cpu().numpy()
    trimesh.Trimesh(np.stack([-v[:, 0], v[:, 1], -v[:, 2]], 1), mesh.faces.cpu().numpy(),
                    vertex_colors=(col * 255).round().astype(np.uint8), process=False).export(os.path.join(out_dir, "ref.ply"))
except Exception as e:  # only to look at
    print("ref.ply:", e)
sp = pipe.sparse_structure_sampler_params
meta = dict(model="pixal3d", repo=repo, type=TYPE, res=int(res), seed=c.SEED, prompt="", image=os.path.basename(img_path),
            width=crop.width, height=crop.height, camera_angle_x=cam_angle, distance=distance, mesh_scale=1.0,
            steps=int(sp["steps"]), ss_steps=int(sp["steps"]), shape_steps=int(pipe.shape_slat_sampler_params["steps"]),
            tex_steps=int(pipe.tex_slat_sampler_params["steps"]), teach_steps=sorted(TEACH),
            mesh_vertices=shape_counts["v"], mesh_faces=shape_counts["f"], fill_holes_skipped=len(fill_holes_calls),
            ss_voxels=int(rec["ss.coords"].shape[0]), up_voxels=int(rec["cas.up_coords"].shape[0]),
            hr_voxels=int(shape_slat.coords.shape[0]), pbr_voxels=int(rec["tdec.coords"].shape[0]),
            stage_s=stages, generate_s=total_s, load_s=load_s, peak_gib=c.peak(),
            backends="trellis2_backends fast stand-ins (FlexGEMM, o_voxel, xformers), NATTEN na2d stand-in, ATTN_BACKEND sdpa")
print(f"type {TYPE}, res {res}: ss {meta['ss_voxels']} voxels, up {meta['up_voxels']}, hr {meta['hr_voxels']}, "
      f"pbr {meta['pbr_voxels']}, mesh {meta['mesh_vertices']} v / {meta['mesh_faces']} f, {total_s:.1f} s", flush=True)
c.save(out_dir, rec, meta)

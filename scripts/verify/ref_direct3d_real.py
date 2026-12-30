"""Direct3D-V3 on the real weights, stage by stage, with the release's own code.

usage: python ref_direct3d_real.py <Direct3D-V3 checkout> <model folder> <DINOv3 folder>
                                   <reference image> <coarse mesh> <out dir>

env: D3D_DTYPE      float32 (default: the F32 yardstick, TF32 off) or the
                    release's float16 / bfloat16 autocast
     D3D_RES        output resolution (default 1024)
     D3D_SEED       2026
     D3D_MAX_TOKENS 180000
     D3D_SAVE_STEPS steps whose denoiser inputs and outputs are kept
                    (default "0,7,14")

The release's pipeline loads every stage at once; this driver runs the same
functions one stage at a time so F32 fits on a 24 GB card:

  BackgroundRemover (BiRefNet) -> prepare_image -> DINOv3FeatureExtractor per
  stage image size -> mesh_patches (the cudavoxelize extension) -> SparseDiT
  through sample_x0 -> sparse_mc_infer (with fill_holes_torch and its
  extension) -> next stage; export_mesh at the end (pyfqmr, 2 M faces).

flash-attn runs as PyTorch SDPA (direct3d_backends.py). Writes to <out>:
  fg.png, pixels.f32 (3 x 1536 x 1536), cond_<size>.f32
  s<res>_coords.i32 (N x 3), s<res>_noise.f32 (every draw, N x 512 each),
  s<res>_sdf.f32, s<res>_mc_v.f32 / s<res>_mc_f.i32 (before hole filling),
  s<res>_v.f32 / s<res>_f.i32 (after), s<res>_step<k>.safetensors (x, t,
  cond and uncond predictions), ref.json (shapes, timings, peak memory),
  output.glb.
"""

import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import direct3d_backends  # noqa: E402

src, model_dir, dino_dir, image_path, mesh_path, out = sys.argv[1:7]
direct3d_backends.install(src)
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import direct3d.schedulers.x0_prediction_sampler as x0s  # noqa: E402
from direct3d.models.checkpoint import load_denoiser  # noqa: E402
from direct3d.models.image_encoder import DINOv3FeatureExtractor  # noqa: E402
from direct3d.utils import sparse_mc  # noqa: E402
from direct3d.utils.image import BackgroundRemover, prepare_image  # noqa: E402
from direct3d.utils.mesh import export_mesh, load_coarse  # noqa: E402
from direct3d.utils.voxelization import mesh_patches  # noqa: E402

DT = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[os.environ.get("D3D_DTYPE", "float32")]
RES = int(os.environ.get("D3D_RES", "1024"))
SEED = int(os.environ.get("D3D_SEED", "2026"))
MAXTOK = int(os.environ.get("D3D_MAX_TOKENS", "180000"))
SAVE_STEPS = {int(s) for s in os.environ.get("D3D_SAVE_STEPS", "0,7,14").split(",") if s}
dev = torch.device("cuda")
info = {"dtype": str(DT), "res": RES, "seed": SEED, "max_tokens": MAXTOK, "stages": {}}


def raw(name, t):
    t = t.detach().cpu().contiguous()
    t.numpy().tofile(os.path.join(out, name))


t0 = time.time()
remover = BackgroundRemover()
fg = remover(image_path, dev)
fg.save(os.path.join(out, "fg.png"))
pixels = prepare_image(fg)
raw("pixels.f32", pixels.float())
del remover
torch.cuda.empty_cache()
info["matte_s"] = time.time() - t0

index = json.load(open(os.path.join(model_dir, "model_index.json")))
configs = {}
for r in (512, 1024, 1536):
    if r > RES:
        break
    folder = index[f"shape_transformers_{r}"]
    configs[r] = (json.load(open(os.path.join(model_dir, folder, "config.json"))), os.path.join(model_dir, folder, "model.safetensors"))

t0 = time.time()
torch.cuda.reset_peak_memory_stats()
enc = DINOv3FeatureExtractor(dino_dir, dtype=DT).to(dev)
conds = {}
for r, (cfg, _) in configs.items():
    size = cfg["image_size"]
    if size not in conds:
        with torch.autocast("cuda", dtype=DT, enabled=DT != torch.float32):
            conds[size] = enc(pixels.to(dev), size)
        raw(f"cond_{size}.f32", conds[size].float())
del enc
torch.cuda.empty_cache()
info["encode_s"] = time.time() - t0
info["encode_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30

mesh = load_coarse(mesh_path)
vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=dev)
faces = torch.tensor(mesh.faces, dtype=torch.int32, device=dev)
info["coarse"] = [len(mesh.vertices), len(mesh.faces)]
generator = torch.Generator(device=dev).manual_seed(SEED)

# Record every draw sample_x0 makes, and the hole filling's input.
draws = []


class _Torch:
    def __getattr__(self, name):
        return getattr(torch, name)

    def randn(self, *a, **k):
        r = torch.randn(*a, **k)
        draws.append(r.detach().float().cpu())
        return r


x0s.torch = _Torch()
pre_fill = {}
_fill = sparse_mc.fill_holes_torch


def _fill_rec(v, f, **k):
    pre_fill["v"], pre_fill["f"] = v.detach().cpu(), f.detach().cpu()
    return _fill(v, f, **k)


sparse_mc.fill_holes_torch = _fill_rec

for r, (cfg, path) in configs.items():
    st = {}
    P = cfg["denoiser"]["patch_size"]
    t0 = time.time()
    coords = mesh_patches(vertices, faces, r, P, MAXTOK)
    st["voxelize_s"] = time.time() - t0
    raw(f"s{r}_coords.i32", coords[:, 1:].int())
    model = load_denoiser(path, cfg["denoiser"], DT).to(dev)
    calls = []

    class Rec(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.out_channels = m.out_channels

        def forward(self, x, index, layout, t, cond):
            y = self.m(x, index, layout, t, cond)
            if len(step_log) in SAVE_STEPS:  # the step now running
                calls.append((x.detach().float().cpu(), float(t[0]), y.detach().float().cpu()))
            return y

    sampling = dict(cfg["sampling"])
    draws.clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rec = Rec(model)
    step_log = []

    def on_step(_res, done, total):
        step_log.append(done)
        # Each kept step: the cond call, then the uncond one when guided.
        k = done - 1
        if calls:
            d = {"x": calls[0][0], "t": torch.tensor([calls[0][1]]), "cond_out": calls[0][2]}
            if len(calls) > 1:
                d["uncond_out"] = calls[1][2]
            save_file({a: b.contiguous() for a, b in d.items()}, os.path.join(out, f"s{r}_step{k}.safetensors"))
            calls.clear()

    with torch.autocast("cuda", dtype=DT, enabled=DT != torch.float32):
        sdf = x0s.sample_x0(rec, coords.int(), conds[cfg["image_size"]], generator, patch_size=P, resolution=r,
                            on_sampling_step=on_step, **sampling)
    torch.cuda.synchronize()
    st["sample_s"] = time.time() - t0
    st["sample_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    st["tokens"] = len(coords)
    with open(os.path.join(out, f"s{r}_noise.f32"), "wb") as f:
        for d in draws:
            d.numpy().tofile(f)
    st["draws"] = len(draws)
    raw(f"s{r}_sdf.f32", sdf.float())
    del model, rec
    torch.cuda.empty_cache()
    t0 = time.time()
    vertices, faces = sparse_mc.sparse_mc_infer(sdf.float(), coords[:, 1:], r, P, mc_threshold=cfg["mc_threshold"])
    st["mc_s"] = time.time() - t0
    raw(f"s{r}_mc_v.f32", pre_fill["v"])
    raw(f"s{r}_mc_f.i32", pre_fill["f"].int())
    raw(f"s{r}_v.f32", vertices.float())
    raw(f"s{r}_f.i32", faces.int())
    st["mc_mesh"] = [len(pre_fill["v"]), len(pre_fill["f"])]
    st["mesh"] = [len(vertices), len(faces)]
    info["stages"][r] = st
    print(r, json.dumps(st), flush=True)

final = export_mesh(vertices, faces, 2_000_000)
final.export(os.path.join(out, "output.glb"))
info["output"] = [len(final.vertices), len(final.faces)]
json.dump(info, open(os.path.join(out, "ref.json"), "w"), indent=1)
print(json.dumps(info))

"""FLiTo 1-step on the real weights, stage by stage, with the release's own classes.

usage: python ref_flito_real.py <ml-flito checkout, with third_party/TRELLIS> <flito_1step.ckpt>
                                <TRELLIS-image-large folder> <RGBA image> <out dir>

Runs, in F32 with TF32 off:
  1. the demo's preprocessing of an image that already has alpha
     (st_paper_utils.determine_crop_and_pad, then preprocess_image_at's
     INTER_AREA resize of premultiplied RGB and alpha, copied from
     demos/flito/fastapi_flito_demo.py);
  2. lito.models.dino.SpatialDinov2 as LiToDiTTrainer builds
     "dinov2_vitl14_reg_rgba_4_11_17_23" (DINOv2 from torch.hub), with the
     checkpoint's patch_encoder weights;
  3. one mean-flow step of dit_imf.MultiHeadFullSelfDiffusionTransformer (the
     checkpoint's own config, EMA weights) from seeded noise, as
     imf_sampling_with_grad does, and unnormalize_latents_v2;
  4. point_decoder.SSLatentDecoder and TRELLIS's SparseStructureDecoder, the
     cells as LiToTrainer's init_coord_src="voxel_decoder" path finds them;
  5. point_decoder.GaussianDecoderXv at those cells.

ppoint's pytorch cross attention casts F32 inputs to BF16 (to mimic
xformers); it is run in F32 here (cross_f32) so the check compares F32 math.

Writes <out>/stages.safetensors, gaussians.safetensors (the first GS_SAVE
cells' Gaussians) and ref.json.
"""

import json
import os
import sys
import time
import types

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

src, ckpt_path, trellis_dir, image_path, out = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, os.path.join(src, "src"))
sys.path.insert(0, os.path.join(src, "libraries", "plibs", "src"))
sys.path.insert(0, os.path.join(src, "third_party", "TRELLIS"))
SEED = int(os.environ.get("FLITO_SEED", "0"))
GS_SAVE = int(os.environ.get("FLITO_GS_SAVE", "2048"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class _Any(types.ModuleType):
    """A stand-in module whose every attribute is a MagicMock (type hints and
    decorators of code paths never run here evaluate at import)."""

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        from unittest.mock import MagicMock

        v = MagicMock(name=f"{self.__name__}.{n}")
        setattr(self, n, v)
        return v


def stub(name, **attrs):
    m = _Any(name)
    m.__dict__.update(attrs)
    m.__path__ = []
    sys.modules[name] = m
    return m


p3 = stub("pytorch3d")
p3.ops = stub("pytorch3d.ops")
try:
    import lito.integrations.trellis  # noqa: F401
except Exception as e:  # noqa: BLE001
    print("lito.integrations.trellis stubbed:", type(e).__name__, e)
    stub("lito.integrations.trellis")
try:
    import lito.models.sparse_mesh_head  # noqa: F401
except Exception as e:  # noqa: BLE001
    print("sparse_mesh_head stubbed:", type(e).__name__, e)
    stub("lito.models.sparse_mesh_head")

from plibs import ppoint  # noqa: E402
from plibs.ppoint import PackedPoint  # noqa: E402


def cross_f32(packed_query_coord, packed_query, packed_kv_coord, packed_key, packed_value, **kw):
    assert len(packed_query_coord.seq_lens) == 1
    q, k, v = (t.unsqueeze(0).permute(0, 2, 1, 3) for t in (packed_query, packed_key, packed_value))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3)[0]


ppoint.cross_softmax_attention_with_packed_qkv_pytorch = cross_f32



def tolerant_import(name):
    """Imports name, standing in empty modules for missing optional dependencies
    (open3d, kaolin and the like, which the parts used here never call)."""
    import importlib

    for _ in range(30):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            print(f"{name}: standing in for missing {e.name}")
            parts = e.name.split(".")
            for i in range(1, len(parts) + 1):
                if ".".join(parts[:i]) not in sys.modules:
                    stub(".".join(parts[:i]))
    raise RuntimeError(name)


st_paper_utils = tolerant_import("lito.eval_scripts.st_paper_utils")
dit_imf = tolerant_import("lito.models.dit_imf")
point_decoder = tolerant_import("lito.models.point_decoder")
SpatialDinov2 = tolerant_import("lito.models.dino").SpatialDinov2

t0 = time.time()
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
sd = ck["state_dict"]
hp = ck["hyper_parameters"]


def sub(prefix):
    return {k[len(prefix):]: v.float() for k, v in sd.items() if k.startswith(prefix)}


# 1. preprocessing (crop on, keep_optical_axis on, fill 0.8, alpha given)
import cv2  # noqa: E402

img = Image.open(image_path)
assert img.mode == "RGBA", f"{image_path}: want an RGBA image with the object cut out, got {img.mode}"
output_np = np.array(img)
alpha = output_np[:, :, 3]
cd = st_paper_utils.determine_crop_and_pad(alpha=torch.from_numpy(alpha).float() / 255.0, keep_optical_axis=True,
                                           fill_ratio=0.8, th_alpha=0.8, pad_x_ratio=0.5, pad_y_ratio=0.5)
rgba = torch.from_numpy(output_np)[cd["crop_y1"]:cd["crop_y2"], cd["crop_x1"]:cd["crop_x2"]].clone()
if any(cd[k] > 0 for k in ("pad_left", "pad_right", "pad_top", "pad_bottom")):
    rgba = torch.nn.functional.pad(rgba, (0, 0, cd["pad_left"], cd["pad_right"], cd["pad_top"], cd["pad_bottom"]),
                                   mode="constant", value=0)
output_np = rgba.numpy()
R = hp["cond_width_px"]
a = output_np[..., 3] / 255.0
pre = output_np[..., :3] / 255.0 * a[..., None]
pre_ds = cv2.resize(pre, (R, R), interpolation=cv2.INTER_AREA)
a_ds = np.clip(cv2.resize(a, (R, R), interpolation=cv2.INTER_AREA), 0.0, 1.0)
straight = np.clip(np.divide(pre_ds, a_ds[..., None], out=np.zeros_like(pre_ds), where=a_ds[..., None] >= 1.0 / 255.0), 0.0, 1.0)
cond_rgba = torch.from_numpy(np.concatenate((straight, a_ds[..., None]), axis=-1)).float()  # (R, R, 4) straight

# 2. image conditioning
pe = SpatialDinov2(model_type="dinov2_vitl14_reg", dino_layer_idxs=[4, 11, 17, 23], dino_normalize_tokens=False,
                   dino_normalize_concat_tokens=True, dino_use_cls=True, dino_use_registers=True,
                   learnable_model_type="linear",
                   learnable_model_params=dict(out_channels=1024, input_types=("rgb", "alpha"), add_layer_norm=False),
                   learnable_model_first_transforms_rgb=True, learnable_add_joint_layernorm=False,
                   width_px=R, height_px=R, resize_antialias=False)
missing, unexpected = pe.load_state_dict(sub("patch_encoder."), strict=False)
assert not unexpected and all(k.startswith("dinov2_model.") for k in missing), (missing[:5], unexpected[:5])
pe = pe.to(dev).eval()
with torch.no_grad():
    c = cond_rgba.to(dev)[None, None]  # (1, 1, R, R, 4)
    rgb, al = c[..., :3], c[..., 3:4]
    cond = pe(premultiplied_rgb=(rgb * al).permute(0, 1, 4, 2, 3), xyz_w=None, plucker=None,
              alpha=al.permute(0, 1, 4, 2, 3), H_c2w=None, intrinsic=None, drop_camera=None)["out_tokens"]
    cond = cond.reshape(1, -1, cond.shape[-1])
del pe
print(f"cond {tuple(cond.shape)} in {time.time() - t0:.0f} s", flush=True)

# 3. generator, one step (cached in <out>/latents.pt: a rerun skips it)
cache = os.path.join(out, "latents.pt")
vp = dict(hp["velocity_estimator_config"]["params"], num_latent=hp["num_latent"], dim_latent=32)
g = torch.Generator().manual_seed(SEED)
x0 = torch.randn(1, hp["num_latent"], 32, generator=g)
if os.path.exists(cache):
    lat = torch.load(cache).to(dev)
else:
    gen = dit_imf.MultiHeadFullSelfDiffusionTransformer(**vp)
    gen.load_state_dict(sub("velocity_estimator_ema.module."), strict=True)
    gen = gen.to(dev).eval()
    with torch.no_grad():
        x = x0.to(dev)
        ts = torch.linspace(hp["t_eps"], 1.0, 2, device=dev)
        one = torch.ones(1, device=dev)
        u = gen(tokens=x, t_start=ts[0].reshape(1), t_end=ts[1].reshape(1), cfg_scale=one * hp["cfg_scale"],
                cfg_start_time=one * 0, cfg_end_time=one, cond=cond, cond_drop_mask=None, modality_idxs=[0],
                attn_backend=None)[0]
        x1 = x + (ts[1] - ts[0]) * u
        lat = x1 * hp["latent_std"] + hp["latent_mean"]
    del gen
    torch.save(lat.cpu(), cache)
print(f"latents in {time.time() - t0:.0f} s", flush=True)

# 4. voxels: LiTo's voxel decoder, TRELLIS's structure decoder, the cells
tk = torch.load(os.environ.get("FLITO_TOKENIZER_CKPT", ckpt_path.replace("flito_1step.ckpt", "lito_new.ckpt")),
                map_location="cpu", weights_only=False, mmap=True)["config"]["plm_config"]["params"]
vd = point_decoder.SSLatentDecoder(**tk["voxel_decoder_config"]["params"])
vd.load_state_dict(sub("pretrained_tokenizer.voxel_decoder."), strict=True)
vd = vd.to(dev).eval()
with torch.no_grad():
    ss = vd(lat)["ss_latent"]
del vd
# TRELLIS's SparseStructureDecoder alone: its packages' __init__ files import
# the whole pipeline (rembg, spconv, ...), so they are bypassed.
tdir = os.path.join(src, "third_party", "TRELLIS", "trellis")
for name, path in (("trellis", tdir), ("trellis.models", os.path.join(tdir, "models")),
                   ("trellis.modules", os.path.join(tdir, "modules"))):
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m
ssvae = tolerant_import("trellis.models.sparse_structure_vae")
from safetensors.torch import load_file  # noqa: E402

base = os.path.join(trellis_dir, "ckpts", "ss_dec_conv3d_16l8_fp16")
args = json.load(open(base + ".json"))["args"]
args["use_fp16"] = False  # F32, as Light
ssd = ssvae.SparseStructureDecoder(**args)
ssd.load_state_dict({k: v.float() for k, v in load_file(base + ".safetensors").items()}, strict=True)
ssd = ssd.float().to(dev).eval()
with torch.no_grad():
    logits = ssd(ss.float())
occ = logits.sigmoid() >= 0.5
bijk = torch.nonzero(occ[:, 0].permute(0, 3, 2, 1), as_tuple=False)
G = occ.shape[-1]
cells = (bijk[:, 1:].float() + 0.5) * (2.0 / G) - 1.0
print(f"{cells.shape[0]} cells in {time.time() - t0:.0f} s", flush=True)

# 5. Gaussians at those cells
gd = point_decoder.GaussianDecoderXv(**tk["gs_decoder_config"]["params"])
gd.load_state_dict(sub("pretrained_tokenizer.gs_decoder."), strict=True)
gd = gd.to(dev).eval()
with torch.no_grad():
    o = gd(latent_coord=PackedPoint(coord=torch.zeros(lat.shape[1], 3, device=dev), seq_lens=[lat.shape[1]]),
           latent=lat[0], given_region_coord=PackedPoint(coord=cells.to(dev), seq_lens=[cells.shape[0]]),
           attn_backend="pytorch")[0]
print("gaussian outputs", {k: tuple(v.shape) for k, v in o.items() if torch.is_tensor(v)}, flush=True)

cpu = lambda t: t.detach().float().cpu().contiguous()  # noqa: E731
save_file({"cond_rgba": cpu(cond_rgba), "cond": cpu(cond), "noise": cpu(x0), "latents": cpu(lat),
           "ss_latent": cpu(ss), "logits": cpu(logits), "cells": cpu(cells)}, os.path.join(out, "stages.safetensors"))
n = min(GS_SAVE, cells.shape[0])
save_file({k: cpu(o[k][:n]) for k in ("xyz_w", "quaternion", "scaling", "opacity", "rgb_sh")},
          os.path.join(out, "gaussians.safetensors"))
Image.fromarray((cond_rgba.numpy() * 255).round().astype(np.uint8)).save(os.path.join(out, "cond.png"))
json.dump({"seed": SEED, "cells": int(cells.shape[0]), "gs_saved": n, "device": str(dev),
           "torch": torch.__version__, "seconds": round(time.time() - t0, 1)},
          open(os.path.join(out, "ref.json"), "w"), indent=1)
print("done", json.load(open(os.path.join(out, "ref.json"))))

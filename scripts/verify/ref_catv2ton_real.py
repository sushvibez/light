#!/usr/bin/env python3
"""Real-weight CatV2TON reference for diffusion/catv2ton_real_test.go:
CatV2TON's own V2TONPipeline (modules/pipeline.py of the code's surviving
copy, github.com/nikhilcfc/CATV2TON) on alibaba-pai/EasyAnimateV4-XL-2-InP
(transformer, vae and scheduler only: 5.0 GB) and zhengchong/CatV2TON's
512-64K attention + PoseNet (1.6 GB), F32 on CUDA with TF32 off (Light's
DiT runs in F32 only), as eval_video_try_on.py calls video_try_on.

    python -I scripts/verify/ref_catv2ton_real.py <out_dir>

Inputs: a person video, its clothes mask video, its DensePose video and a
garment image. Light makes none of the DensePose video; CatV2TON makes
masks and DensePose with its AutoMasker (detectron2's DensePose + SCHP, the
copy of detectron2 in the code is compiled for Python 3.9 on Linux and is
not pip-installable), so they are arguments, as ViViD's test set has them
(videos/, agnostic_mask_smoothed/, densepose/, images/):

  C2_VIDEO     the person video (.mp4) or a folder of frames
  C2_MASK      the mask video or folder (white: repaint); thresholded at 0.5
  C2_POSE      the DensePose video or folder (VIRIDIS part map); optional:
               without it the run is without the PoseNet
  C2_GARMENT   the garment image
  C2_AUTOMASK  1: make the mask and DensePose videos with the code's
               AutoMasker instead (needs its detectron2 to import and
               zhengchong/CatVTON's DensePose/ and SCHP/ weights, 0.5 GB);
               C2_MASK_TYPE upper (default), lower or overall

Other environment:
  C2_CODE      a CatV2TON checkout (default: the copy cloned at COMMIT under
               $LIGHT_SRC)
  C2_BASE, C2_FINETUNED   the weight repos or folders (defaults above)
  C2_FRAMES    frames used from the start (default 40: two clips of 24 with
               8 overlapping), a multiple of 4
  C2_SLICE, C2_PRE        slice_frames / pre_frames (default 24, 8)
  SIZE         WxH (default 384x512, the 512-64K version's size); frames,
               masks and pose are centre-cropped to it and resized (Lanczos;
               masks nearest), the garment likewise
  STEPS        default 10 (the evaluation uses 20)
  GUIDANCE     default 3.0; AdaCN on
  SEED         default 42

Changes for the comparison, none in the computation: the VAE encodings
take the posterior mean where CatV2TON samples (Light takes the mean); the
initial noise of each clip and the DDPM variance noise are drawn from
seeded CPU generators and recorded (inits, noises, flattened in order).

Writes <out_dir>/: frames/, masks/, pose/ (PNG per frame, at SIZE, as the
pipeline got them), garment.png, ref.safetensors (inits, noises, video:
the unpainted output (1, 3, F, H, W) in [0, 1]) and ref.json (clips, the
init shapes, steps, timing, peak memory).
"""
import ast, glob, json, os, sys, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import port_real_common as c  # noqa: E402

COMMIT = "d8abdab93c9e3ffc89f6f9e13dbbee6b88e85cfc"
out_dir = os.path.abspath(sys.argv[1])
code = c.checkout("C2", "https://github.com/nikhilcfc/CATV2TON", COMMIT)
W, H = c.size((384, 512))
STEPS = c.steps(10)
GUIDANCE = float(os.environ.get("GUIDANCE", "3.0"))
NF = int(os.environ.get("C2_FRAMES", "40"))
SLICE, PRE = int(os.environ.get("C2_SLICE", "24")), int(os.environ.get("C2_PRE", "8"))
assert NF % 4 == 0, "C2_FRAMES must be a multiple of 4"


def fit(img, resample):
    """Centre-crop to W:H, resize to W x H."""
    w, h = img.size
    if w * H > h * W:
        nw = h * W // H
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = w * H // W
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return img.resize((W, H), resample)


def read_frames(path, resample):
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
        ims = [Image.open(f).convert("RGB") for f in files[:NF]]
    else:
        from torchvision.io import read_video
        v = read_video(path, pts_unit="sec", output_format="THWC")[0][:NF]
        ims = [Image.fromarray(f.numpy()) for f in v]
    if len(ims) < NF:
        raise SystemExit(f"{path}: {len(ims)} frames, C2_FRAMES is {NF}")
    return [fit(im, resample) for im in ims]


def need(var):
    p = os.environ.get(var)
    if not p or not os.path.exists(p):
        raise SystemExit(f"CatV2TON needs {var} (see the docstring): Light cannot make DensePose videos, "
                         f"and CatV2TON's AutoMasker needs its own detectron2 (C2_AUTOMASK=1)")
    return p


frames = read_frames(need("C2_VIDEO"), Image.LANCZOS)
garment = fit(Image.open(need("C2_GARMENT")).convert("RGB"), Image.LANCZOS)
as_video = lambda ims: torch.from_numpy(np.stack([np.asarray(i) for i in ims])).float().permute(3, 0, 1, 2)[None] / 255
src_v = as_video(frames) * 2 - 1  # (1, C, F, H, W) in [-1, 1]

sys.path.insert(0, code)
if os.environ.get("C2_AUTOMASK") == "1":
    import cv2
    from huggingface_hub import snapshot_download
    from modules.cloth_masker import AutoMasker
    ck = snapshot_download("zhengchong/CatVTON", allow_patterns=["DensePose/*", "SCHP/*"])
    am = AutoMasker(densepose_ckpt=os.path.join(ck, "DensePose"), schp_ckpt=os.path.join(ck, "SCHP"), device="cuda")
    r = am.process_video(mask_type=os.environ.get("C2_MASK_TYPE", "upper"), video_tensor=(src_v[0].permute(1, 0, 2, 3) + 1) / 2,
                         densepose_colormap=cv2.COLORMAP_VIRIDIS)
    tolist = lambda t: [Image.fromarray(f.permute(1, 2, 0).cpu().numpy().astype(np.uint8)).convert("RGB") for f in t.permute(1, 0, 2, 3)]
    masks, poses = tolist(r["mask"]), tolist(r["densepose"])
    del am
    torch.cuda.empty_cache()
else:
    # modules/__init__ imports the mask maker (detectron2, OpenCV); the
    # pipeline needs neither: load modules/ as a bare package.
    if "cv2" not in sys.modules:
        try:
            import cv2  # noqa: F401
        except ImportError:
            sys.modules["cv2"] = types.ModuleType("cv2")
    du = types.ModuleType("data.utils")
    du.densepose_to_rgb = None
    sys.modules["data.utils"] = du
    masks = read_frames(need("C2_MASK"), Image.NEAREST)
    poses = read_frames(os.environ["C2_POSE"], Image.NEAREST) if os.environ.get("C2_POSE") else None
masks = [Image.fromarray(np.where(np.asarray(m.convert("L")) >= 128, 255, 0).astype(np.uint8)).convert("RGB") for m in masks]
pkg = types.ModuleType("modules")
pkg.__path__ = [os.path.join(code, "modules")]
sys.modules.setdefault("modules", pkg)
# The pipeline imports two helpers from EasyAnimate's text pipeline (which
# imports transformers' MT5 classes): take them alone.
pm = types.ModuleType("easyanimate.pipeline.pipeline_easyanimate_multi_text_encoder")
from diffusers.models.embeddings import get_2d_rotary_pos_embed  # noqa: E402

pm.get_2d_rotary_pos_embed = get_2d_rotary_pos_embed
src = open(os.path.join(code, "easyanimate", "pipeline", "pipeline_easyanimate_multi_text_encoder.py")).read()
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name == "get_resize_crop_region_for_grid":
        exec(compile(ast.Module([node], []), "pipeline_easyanimate_multi_text_encoder.py", "exec"), pm.__dict__)
sys.modules[pm.__name__] = pm
from modules.pipeline import V2TONPipeline  # noqa: E402

os.makedirs(out_dir, exist_ok=True)
for name, ims in (("frames", frames), ("masks", masks), ("pose", poses)):
    if ims is None:
        continue
    os.makedirs(os.path.join(out_dir, name), exist_ok=True)
    for i, im in enumerate(ims):
        im.save(os.path.join(out_dir, name, f"{i:04d}.png"))
garment.save(os.path.join(out_dir, "garment.png"))
mask_v = as_video(masks)
pose_v = as_video(poses) * 2 - 1 if poses is not None else None
cloth = ((torch.from_numpy(np.asarray(garment)).float().permute(2, 0, 1) / 255 - 0.5) / 0.5)[None, :, None]  # ToTensor + Normalize

base = c.fetch(os.environ.get("C2_BASE", "alibaba-pai/EasyAnimateV4-XL-2-InP"),
               ["model_index.json", "transformer/*", "vae/*", "scheduler/*"])
fine_repo = os.environ.get("C2_FINETUNED", "zhengchong/CatV2TON")
fine = os.path.join(c.fetch(fine_repo, ["config.json", "512-64K/*"]), "512-64K") if not os.path.isdir(fine_repo) else fine_repo
torch.set_grad_enabled(False)
t0 = time.time()
pipe = V2TONPipeline(base_model_path=base, finetuned_model_path=fine, load_pose=pose_v is not None,
                     torch_dtype=torch.float32, device="cuda", allow_tf32=False)
load_s = time.time() - t0
enc_orig = pipe.vae.encode


def enc_mean(x, *a, **k):  # latent_dist.sample() -> the posterior mean
    post = enc_orig(x, *a, **k)[0]
    return (types.SimpleNamespace(sample=post.mode, mode=post.mode),)


pipe.vae.encode = enc_mean
inits, noises, stamps = [], [], []
g = torch.Generator().manual_seed(c.SEED)
gs = torch.Generator().manual_seed(c.SEED + 1)
den_orig, sched = pipe.denoising, pipe.noise_scheduler
step_orig = sched.step


def den(**kw):
    b, ch, f, h, w = kw["masked_latents"].shape
    z = torch.randn((b, ch, f + 1, h, w), generator=g)  # V2TONPipeline draws torch.randn of this shape
    inits.append(z.clone())
    return den_orig(noise_latents=z.to("cuda"), **kw)


def step(model_output, t, sample, generator=None, **kw):
    st = gs.get_state()
    noises.append(torch.randn(model_output.shape, generator=gs))  # DDPMScheduler.step's variance noise
    gs.set_state(st)
    out = step_orig(model_output, t, sample, generator=gs, **kw)
    c.sync()
    stamps.append(time.time())
    return out


pipe.denoising, sched.step = den, step
torch.cuda.reset_peak_memory_stats()
c.sync()
t0 = time.time()
res = pipe.video_try_on(source_video=src_v, mask_video=mask_v, condition_image=cloth, pose_video=pose_v,
                        num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=gs, slice_frames=SLICE,
                        pre_frames=PRE, use_adacn=True)  # (1, F, H, W, C) in [-1, 1]
c.sync()
gen_s = time.time() - t0
video = res.float().cpu().permute(0, 4, 1, 2, 3) * 0.5 + 0.5  # not clamped, as Light's Unpainted
steady = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else gen_s
c.save(out_dir, {"inits": torch.cat([z.flatten() for z in inits]), "noises": torch.cat([z.flatten() for z in noises]),
                 "video": video, "image": video[:, :, 0]},
       dict(model="catv2ton", repo=fine_repo, base=base, version="512-64K", prompt="", width=W, height=H, frames=NF,
            steps=STEPS, guidance=GUIDANCE, slice_frames=SLICE, pre_frames=PRE, pose=pose_v is not None,
            clips=len(inits), init_shapes=[list(z.shape) for z in inits], noise_shapes=[list(z.shape) for z in noises],
            seed=c.SEED, load_s=load_s, generate_s=gen_s, steady_step_s=steady, peak_gib=c.peak()))

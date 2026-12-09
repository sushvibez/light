#!/usr/bin/env python3
"""CatV2TON video try-on reference (CatV2TON's own classes, CPU, F32) for
models/catv2ton_test.go.

    python -I scripts/verify/ref_catv2ton.py <CatV2TON checkout> <out dir>

CatV2TON (Zheng-Chong/CatV2TON; the GitHub repository is gone, a copy with
its history is nikhilcfc/CATV2TON; weights zhengchong/CatV2TON, CC BY-NC-ND
4.0) is EasyAnimate V4 (alibaba-pai/EasyAnimateV4-XL-2-InP: a HunyuanDiT
with 3D attention over all frames, MagViT VAE) without text: the garment's
latent is frame 0 of the DiT's sequence (temporal concatenation), the
masked person video's latents the rest. CatV2TON retrains every block's
self-attention (attn1) and adds a one-block PoseNet on the DensePose
video's latents, added after block 0. Classifier-free guidance on the
garment frame (unconditional: a zero latent there), DDPM (v prediction),
long videos in overlapping clips of slice_frames, each clip's first
pre_frames taken from the previous clip's result and its statistics matched
to it (AdaCN).

This script writes <out dir> as the two checkpoints' layouts with tiny
random weights (seeded): base/{transformer,vae,scheduler} (EasyAnimate's
layout: HunyuanTransformer3DModel and AutoencoderKLMagvit configs and
safetensors, the real DDPMScheduler config) and finetuned/{attention,
posenet}/model.safetensors (CatV2TON's), then runs V2TONPipeline (loaded
from them by its own code) on a 20-frame 32 x 48 video with a garment, a
mask and a DensePose video: 3 steps, slice_frames 8, pre_frames 4, guidance
3 with AdaCN and the pose (run "adacn"), and guidance 1 without either
(run "plain"). The VAE is tiny enough that its tiled decoding and the
smoothing pass (more latent frames than mini_batch_encoder) both run.

Changes for the test, none in the computation: the VAE encodings take the
posterior mean where CatV2TON samples (Light takes the mean); the initial
noise of each clip and the DDPM variance noise are recorded (drawn from a
seeded generator); the timestep embedding's text pooler, which gets an
all-zero T5 input of 256 x 2048 in the real model, gets zeros of the tiny
pooler's size (text_len_t5 x cross_attention_dim_t5).
"""
import ast, json, os, shutil, sys, types

import numpy as np
import torch
from safetensors.torch import save_file

root, out_dir = sys.argv[1:3]
sys.path.insert(0, root)
# CatV2TON's modules/__init__ imports its mask maker (detectron2, OpenCV);
# the pipeline needs neither: load modules/ as a bare package, stub cv2 and
# data.utils, and take the two helpers the pipeline imports from
# EasyAnimate's text pipeline (which imports transformers' MT5) alone.
sys.modules["cv2"] = types.ModuleType("cv2")
du = types.ModuleType("data.utils")
du.densepose_to_rgb = None
sys.modules["data.utils"] = du
pkg = types.ModuleType("modules")
pkg.__path__ = [os.path.join(root, "modules")]
sys.modules["modules"] = pkg
pm = types.ModuleType("easyanimate.pipeline.pipeline_easyanimate_multi_text_encoder")
from diffusers.models.embeddings import get_2d_rotary_pos_embed  # noqa: E402

pm.get_2d_rotary_pos_embed = get_2d_rotary_pos_embed
src = open(os.path.join(root, "easyanimate", "pipeline", "pipeline_easyanimate_multi_text_encoder.py")).read()
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name == "get_resize_crop_region_for_grid":
        exec(compile(ast.Module([node], []), "pipeline_easyanimate_multi_text_encoder.py", "exec"), pm.__dict__)
sys.modules[pm.__name__] = pm

import easyanimate.models.embeddings as ea_emb  # noqa: E402
from easyanimate.models.autoencoder_magvit import AutoencoderKLMagvit  # noqa: E402
from easyanimate.models.transformer3d import HunyuanTransformer3DModel  # noqa: E402
from modules.pipeline import V2TONPipeline  # noqa: E402
from modules.posenet import PoseNet  # noqa: E402

torch.set_grad_enabled(False)
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
base, fine = os.path.join(out_dir, "base"), os.path.join(out_dir, "finetuned")
for d in ("transformer", "vae", "scheduler"):
    os.makedirs(os.path.join(base, d))
for d in ("attention", "posenet"):
    os.makedirs(os.path.join(fine, d))

T5_LEN, T5_DIM = 7, 16
tcfg = {
    "_class_name": "HunyuanTransformer3DModel", "activation_fn": "gelu-approximate", "after_norm": False,
    "attention_head_dim": 8, "basic_block_type": "basic", "cross_attention_dim": 16,
    "cross_attention_dim_t5": T5_DIM, "hidden_size": 16, "in_channels": 12, "learn_sigma": True,
    "mlp_ratio": 4.3637, "n_query": 4, "norm_type": "layer_norm", "num_attention_heads": 2, "num_layers": 6,
    "out_channels": 8, "patch_size": 2, "pooled_projection_dim": 8, "projection_dim": 8, "sample_size": 8,
    "text_len": 3, "text_len_t5": T5_LEN, "time_position_encoding": True,
    "time_position_encoding_type": "2d_rope",
}
vcfg = {
    "_class_name": "AutoencoderKLMagvit", "act_fn": "silu", "cache_compression_vae": True, "cache_mag_vae": False,
    "ch": 8, "ch_mult": [1, 2, 2, 2],
    "down_block_types": ["SpatialDownBlock3D", "SpatialTemporalDownBlock3D", "SpatialTemporalDownBlock3D", "SpatialTemporalDownBlock3D"],
    "up_block_types": ["SpatialUpBlock3D", "SpatialTemporalUpBlock3D", "SpatialTemporalUpBlock3D", "SpatialTemporalUpBlock3D"],
    "in_channels": 3, "latent_channels": 4, "layers_per_block": 2, "mid_block_attention_type": "3d",
    "mid_block_num_attention_heads": 1, "mid_block_type": "MidBlock3D", "mid_block_use_attention": True,
    "mini_batch_decoder": 2, "mini_batch_encoder": 4, "norm_num_groups": 4, "num_attention_heads": 1,
    "out_channels": 3, "scaling_factor": 0.18215, "slice_compression_vae": False, "slice_mag_vae": False,
    "spatial_group_norm": False, "tile_overlap_factor": 0.25, "tile_sample_min_size": 32, "upcast_vae": False,
    "use_tiling": False, "use_tiling_decoder": True, "use_tiling_encoder": False,
}
# alibaba-pai/EasyAnimateV4-XL-2-InP's scheduler/scheduler_config.json
scfg = {"_class_name": "DDPMScheduler", "beta_end": 0.03, "beta_schedule": "scaled_linear", "beta_start": 0.00085,
        "clip_sample": False, "clip_sample_range": 1.0, "dynamic_thresholding_ratio": 0.995, "num_train_timesteps": 1000,
        "prediction_type": "v_prediction", "rescale_betas_zero_snr": False, "sample_max_value": 1.0,
        "set_alpha_to_one": False, "skip_prk_steps": True, "steps_offset": 1, "thresholding": False,
        "timestep_spacing": "leading", "trained_betas": None, "variance_type": "fixed_small"}
for d, c, n in (("transformer", tcfg, "config.json"), ("vae", vcfg, "config.json"), ("scheduler", scfg, "scheduler_config.json")):
    json.dump(c, open(os.path.join(base, d, n), "w"), indent=2)

torch.manual_seed(601)


def randomise(m):
    for name, p in m.named_parameters():
        if name.endswith("bias") or "norm" in name:
            p.copy_(p + 0.1 * torch.randn_like(p))
        else:
            p.copy_(0.5 * p + 0.3 * torch.randn_like(p) / max(1, p[0].numel()) ** 0.5)


def save(sd, path):
    save_file({k: v.detach().contiguous().clone() for k, v in sd.items()}, path)


tr = HunyuanTransformer3DModel.from_config(tcfg)
randomise(tr)
save(tr.state_dict(), os.path.join(base, "transformer", "diffusion_pytorch_model.safetensors"))
vae = AutoencoderKLMagvit.from_config(vcfg)
randomise(vae)
save(vae.state_dict(), os.path.join(base, "vae", "diffusion_pytorch_model.safetensors"))
# CatV2TON's attention checkpoint: every block's attn1, keyed as the
# pipeline loads it, into a ModuleList of every module whose name holds
# "attn1" (attn1 and its children: block i's attn1 is item stride·i; the
# real file's stride is 9).
attn = torch.nn.ModuleList([b.attn1 for b in HunyuanTransformer3DModel.from_config(tcfg).blocks])
randomise(attn)
stride = sum("attn1" in n for n, _ in tr.named_modules()) // tcfg["num_layers"]
save({"%d.%s" % (stride * int(k.split(".", 1)[0]), k.split(".", 1)[1]): v for k, v in attn.state_dict().items()},
     os.path.join(fine, "attention", "model.safetensors"))
print("attention stride", stride)
pcfg = dict(tcfg, in_channels=4)
pose = PoseNet(**pcfg)
randomise(pose)
save(pose.state_dict(), os.path.join(fine, "posenet", "model.safetensors"))

# The pooler's T5 input: zeros of the tiny pooler's size (see above).
_zeros = torch.zeros
ea_emb.torch = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
ea_emb.torch.zeros = lambda *a, **k: _zeros(a[0], T5_LEN, T5_DIM, **k) if a[1:] == (256, 2048) else _zeros(*a, **k)

pipe = V2TONPipeline(base_model_path=base, finetuned_model_path=fine, load_pose=True,
                     torch_dtype=torch.float32, device="cpu", allow_tf32=False)
for i, b in enumerate(pipe.transformer3d.blocks):
    assert torch.equal(b.attn1.to_q.weight, attn[i].to_q.weight), "attention weights not loaded into block %d" % i
enc_orig = pipe.vae.encode


def enc_mean(x, *a, **k):  # latent_dist.sample() -> the posterior mean
    post = enc_orig(x, *a, **k)[0]
    return (types.SimpleNamespace(sample=post.mode, mode=post.mode),)


pipe.vae.encode = enc_mean

F, H, W = 20, 48, 32
rng = np.random.default_rng(602)
tt, yy, xx = np.mgrid[0:F, 0:H, 0:W]
video = np.stack([120 + 80 * np.sin((xx + 2 * tt) / 4.0), 60 + 3 * yy - tt, 200 - 4 * xx + tt], -1) + rng.integers(0, 30, (F, H, W, 3))
video = np.clip(video, 0, 255).astype(np.uint8)
mask = np.zeros((F, H, W), np.uint8)
for t in range(F):
    mask[t, 12 + t // 4:38, 6 + t // 5:26] = 255
posev = np.zeros((F, H, W, 3), np.uint8)  # a DensePose-like part map: flat coloured regions moving
for t in range(F):
    posev[t, 8:44, 8 + t // 4:24 + t // 4] = (40, 90, 200)
    posev[t, 14:30, 4:28] = (220, 160 - 2 * t, 30)
garment = np.stack([200 - 3 * yy[0], 50 + 4 * xx[0], 90 + 60 * np.cos(yy[0] / 3.0)], -1) + rng.integers(0, 30, (H, W, 3))
garment = np.clip(garment, 0, 255).astype(np.uint8)

as_video = lambda a: torch.from_numpy(a).float().permute(3, 0, 1, 2).unsqueeze(0) / 255.0  # (1, C, F, H, W) in [0, 1]
src_v = as_video(video) * 2 - 1
mask_v = as_video(np.repeat(mask[..., None], 3, -1))
pose_v = as_video(posev) * 2 - 1
cloth = ((torch.from_numpy(garment).float().permute(2, 0, 1) / 255.0 - 0.5) / 0.5).unsqueeze(0).unsqueeze(2)  # ToTensor + Normalize

den_orig = pipe.denoising
sched = pipe.noise_scheduler
step_orig = sched.step


def run(seed, guidance, adacn, with_pose, steps=3, slice_frames=8, pre_frames=4):
    rec = {"init": [], "noise": []}
    g = torch.Generator().manual_seed(seed)

    def den(**kw):
        b, c, f, h, w = kw["masked_latents"].shape
        z = torch.randn((b, c, f + 1, h, w), generator=g)  # V2TONPipeline draws torch.randn of this shape
        rec["init"].append(z.clone())
        return den_orig(noise_latents=z, **kw)

    gs = torch.Generator().manual_seed(seed + 1)

    def step(model_output, t, sample, generator=None, **kw):
        st = gs.get_state()
        rec["noise"].append(torch.randn(model_output.shape, generator=gs))  # DDPMScheduler.step's variance noise (t > 0)
        rec.setdefault("pred0", model_output.clone())
        gs.set_state(st)
        return step_orig(model_output, t, sample, generator=gs, **kw)

    enc_rec, dec_rec = [], []
    slice_orig, decl_orig = pipe._slice_vae, pipe.decode_latents

    def slice_vae(x):
        y = slice_orig(x)
        enc_rec.append(y.clone())
        return y

    def decode_latents(z):
        dec_rec.append(z.clone())
        return decl_orig(z)

    pipe._slice_vae, pipe.decode_latents = slice_vae, decode_latents
    pipe.denoising, sched.step = den, step
    res = pipe.video_try_on(source_video=src_v.clone(), mask_video=mask_v.clone(), condition_image=cloth.clone(),
                            pose_video=pose_v.clone() if with_pose else None, num_inference_steps=steps,
                            guidance_scale=guidance, generator=gs, slice_frames=slice_frames, pre_frames=pre_frames,
                            use_adacn=adacn)  # (1, F, H, W, C) in [-1, 1]
    pipe.denoising, sched.step = den_orig, step_orig
    pipe._slice_vae, pipe.decode_latents = slice_orig, decl_orig
    rec["encoded"], rec["latents"] = enc_rec, dec_rec[0]
    print("run", seed, "clips", len(rec["init"]), "steps", len(rec["noise"]), "timesteps", sched.timesteps.tolist(),
          "out", tuple(res.shape), "mean", res.mean().item())
    return res, rec


def repaint(person, mask, result):  # eval_video_try_on.py's repaint, (B, C, F, H, W)
    k = person.size(-1) // 50
    if k % 2 == 0:
        k += 1
    m = mask.permute(0, 2, 1, 3, 4).flatten(0, 1)
    m = torch.nn.functional.avg_pool2d(m, k, stride=1, padding=k // 2)
    m = m.unflatten(0, (person.size(0), -1)).permute(0, 2, 1, 3, 4)
    return person * (1 - m) + result * m


out = {
    "video": torch.from_numpy(video), "mask": torch.from_numpy(mask), "pose": torch.from_numpy(posev),
    "garment": torch.from_numpy(garment),
}
meta = {}
for name, seed, guidance, adacn, with_pose in (("adacn", 603, 3.0, True, True), ("plain", 605, 1.0, False, False)):
    res, rec = run(seed, guidance, adacn, with_pose)
    out[name + ".out"] = res[0]
    out[name + ".init"] = torch.cat([z.flatten() for z in rec["init"]])
    out[name + ".noise"] = torch.cat([z.flatten() for z in rec["noise"]])
    # Intermediates: the masked video's latents (scaled), clip 0's first
    # guided prediction, and the joined latents before decoding.
    out[name + ".enc_masked"] = rec["encoded"][0][0]
    out[name + ".pred0"] = rec["pred0"][0]
    out[name + ".latents"] = rec["latents"][0]
    if name == "adacn":
        out[name + ".repaint"] = repaint(src_v, mask_v, res.permute(0, 4, 1, 2, 3))[0].permute(1, 2, 3, 0)
    meta[name] = json.dumps({"guidance": guidance, "adacn": adacn, "pose": with_pose, "steps": 3, "slice_frames": 8,
                             "pre_frames": 4, "clips": len(rec["init"]),
                             "init_shapes": [list(z.shape) for z in rec["init"]]})
save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(out_dir, "ref.safetensors"), metadata=meta)
print("wrote", out_dir, sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out_dir) for f in fs), "bytes")

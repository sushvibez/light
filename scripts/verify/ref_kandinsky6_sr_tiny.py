#!/usr/bin/env python3
"""Tiny Kandinsky 6.0 VSR bundle (diffusers' Kandinsky6SRPipeline with random
weights) and its reference outputs, for diffusion/kandinsky6_sr_test.go.

The bundle: a 2-block SR transformer (model_dim 32, 2 heads, NABLA window
(3, 1, 1) so the top-cdf selection matters), a 4-level K-VAE (8x in space,
4x in time, 4 latent channels), a latent upscaler bank (x2, x4), the PiFlow
scheduler (2 steps); tiles of 128 pixels. ref.safetensors holds (computed in
F64, stored F32):
  video     the input clip (1, 3, 5, 72, 80) in [-1, 1]
  pre       its x2.25 pre-upscale (bilinear)
  lat       encode_video(pre)
  dec_lat   decode_latents(lat)
  up4       the x4 upscaler on lat[..., :4, :4]
  lq_<i>    tile i's upscaled latents (x2), noise_<i> its noise (channel-last)
  t0_in_<s> / t0_out_<s> / t0_x_<s>  tile 0, step s: the latent fed in, the
            raw transformer output, the latent after the step
  t0_dec    tile 0's decoded pixels (F16)
  mask_<b>  tile 0, step 0, block b: the NABLA block mask (heads, nb, nb)
  out       the pipeline's output in [0, 1] (F16)

Attention: eager flex attention ignores a BlockMask built without a mask_mod
(it computes dense attention); the compiled kernel the release runs under
(compile_repeated_blocks, as its model card asks) attends to the kept
blocks only. kandinsky6_sr_ref.sparse_attention gives that behaviour
without compiling.

    python ref_kandinsky6_sr_tiny.py <out dir>
"""
import json, os, sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kandinsky6_sr_ref import use_sparse_attention

import diffusers.models.transformers.transformer_kandinsky6_sr as trmod
import diffusers.pipelines.kandinsky6.pipeline_kandinsky6_sr as pipemod
from diffusers import (Kandinsky6SRLatentUpscalerBank, Kandinsky6SRPipeline, Kandinsky6SRTransformer3DModel,
                       Kandinsky6SRVAE, PiflowScheduler)

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
torch.set_num_threads(1)

tr = Kandinsky6SRTransformer3DModel(in_visual_dim=4, out_visual_dim=40, time_dim=16, model_dim=32, ff_dim=64,
                                    num_visual_blocks=2, axes_dims=(4, 6, 6), nabla_threshold=0.8,
                                    nabla_window=(3, 1, 1), tile_sizes=((128, 128), (128, 256), (256, 128)))
vae = Kandinsky6SRVAE(latent_channels=4, encoder_block_out_channels=(8, 8, 16, 16),
                      decoder_block_out_channels=(8, 8, 16, 16), layers_per_block=2, temporal_compression_ratio=4,
                      temporal_compression_start_level=1, scaling_factor=0.9)
ups = Kandinsky6SRLatentUpscalerBank(in_channels=4, stage_channels=(8, 8, 4), num_pre_blocks=2, num_mid_blocks=2,
                                     num_post_blocks=1, num_x2_adapter_blocks=1, scales=(2, 4), scaling_factor=0.9)
with torch.no_grad():
    for m in (tr, vae, ups):
        for n, p in m.named_parameters():
            if p.dim() <= 1 or "gamma" in n:
                p.copy_(1 + 0.2 * torch.randn_like(p) if ("norm" in n or "gamma" in n) else 0.1 * torch.randn_like(p))
    tr.pooled_bias.copy_(0.1 * torch.randn_like(tr.pooled_bias))
    # Keep the decoder's latent modulation near identity: random conv_y /
    # conv_b make the tiny decoder chaotic (F32 vs F64 differ by 6e-3).
    for n, p in vae.named_parameters():
        if "conv_y" in n or "conv_b" in n:
            p.mul_(0.1)
            if "conv_y.bias" in n:
                p.add_(1)
sched = PiflowScheduler(shift=5.0, n_grid=10, eps=1e-6, final_step_size_scale=0.5, num_policy_substeps=128)
pipe = Kandinsky6SRPipeline(transformer=tr, vae=vae, scheduler=sched, latent_upscaler=ups)
pipe.save_pretrained(out)
# The references are computed in F64 (the random VAE amplifies F32 rounding
# to ~2e-4), so the tests measure Light's own F32 error.
for m in (tr, vae, ups):
    m.double()

refs = {}
video = (torch.rand(1, 3, 5, 72, 80) * 2 - 1).double()
# Smooth it a little so the VAE sees structure.
video = torch.nn.functional.avg_pool3d(video, (1, 3, 3), stride=1, padding=(0, 1, 1)).clamp(-1, 1)
refs["video"] = video

masks, calls, noises = [], [], []
orig_mask = trmod.nabla_block_mask


def rec_mask(q, k, sta, thr=0.9, block_size=64):
    bm = orig_mask(q, k, sta, thr, block_size)
    masks.append(bm.to_dense()[0].float().clone())  # (heads, nb, nb)
    return bm


trmod.nabla_block_mask = rec_mask
use_sparse_attention()
orig_randn = pipemod.randn_tensor


def rec_randn(*a, **kw):
    n = orig_randn(*a, **kw)
    noises.append(n.clone())
    return n


pipemod.randn_tensor = rec_randn
orig_fwd = tr.forward


def rec_fwd(hidden_states, timestep, return_dict=True):
    o = orig_fwd(hidden_states=hidden_states, timestep=timestep, return_dict=return_dict)
    calls.append((hidden_states[..., :4].clone(), (o[0] if not return_dict else o.sample).clone()))
    return o


tr.forward = rec_fwd
orig_step = sched.step
steps_x = []


def rec_step(*a, **kw):
    r = orig_step(*a, **kw)
    steps_x.append(r[0].clone())
    return r


sched.step = rec_step

with torch.no_grad():
    o = pipe(video=video.permute(0, 2, 1, 3, 4), resolution_scale=2.25, num_inference_steps=2, generator=torch.Generator().manual_seed(7),
             output_type="pt").frames
    refs["out"] = o.half()
    pre = torch.nn.functional.interpolate(video.permute(0, 2, 1, 3, 4).flatten(0, 1), size=(80, 88), mode="bilinear",
                                          align_corners=False).unflatten(0, (1, 5)).permute(0, 2, 1, 3, 4)
    refs["pre"] = pre
    lat = pipe.encode_video(pre)
    refs["lat"] = lat
    refs["dec_lat"] = pipe.decode_latents(lat)
    refs["up4"] = ups(lat[:, :, :, :4, :4], scale=4, return_dict=False)[0]
    tops, lefts = pipemod._tile_positions(80, 64, 0.2, 8), pipemod._tile_positions(88, 64, 0.2, 8)
    grid = [(t, l) for t in tops for l in lefts]
    for i, (t, l) in enumerate(grid):
        refs[f"lq_{i}"] = ups(lat[:, :, :, t // 8:(t + 64) // 8, l // 8:(l + 64) // 8], scale=2, return_dict=False)[0]
        refs[f"noise_{i}"] = noises[i]
    for s in range(2):
        refs[f"t0_in_{s}"] = calls[s][0]
        refs[f"t0_out_{s}"] = calls[s][1]
        refs[f"t0_x_{s}"] = steps_x[s]
    refs["t0_dec"] = pipe.decode_latents(steps_x[1].permute(0, 4, 1, 2, 3)).half()
    for b in range(2):
        refs[f"mask_{b}"] = masks[b]
print({k: tuple(v.shape) for k, v in refs.items()}, "masks kept", [float(m.mean()) for m in masks[:2]],
      "tiles", grid)
save_file({k: (v if v.dtype == torch.float16 else v.float()).contiguous() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))

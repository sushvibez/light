#!/usr/bin/env python3
"""Speed and parity reference for TestMiniMaxH3TruncatedMatchesDiffusers: the
real MiniMax-H3 transformer config with few blocks and random weights, at a
real sequence length, so one block's work can be measured on a small GPU.

    python -I scripts/verify/ref_minimax_h3_trunc.py <out_dir> [layers height width frames]

Writes <out_dir>/transformer (diffusers folder, BF16 with the F32 modules kept)
unless it is there, <out_dir>/ref-<H>x<W>x<F>.safetensors (inputs, velocities)
and .json (seconds per forward, warm-up dropped). ADALN_STD (default 0.004)
scales the random modulation: at 0.06 the blocks weigh in the output. F32=1
adds the F32 model's velocities (small sizes). PROFILE=1 prints the CUDA kernel
profile of one forward.
"""
import json, os, sys, time

import torch
from diffusers import MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep, MiniMaxH3SetTimestepsStep
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (align_num_frames, audio_latent_num_frames,
                                                                     video_latent_num_frames)
from safetensors.torch import save_file

out = sys.argv[1]
LAYERS, H, W, FRAMES = (int(a) for a in (sys.argv[2:6] if len(sys.argv) >= 6 else (6, 768, 1344, 124)))
NT = 40
tdir = os.path.join(out, "transformer")
dev = "cuda"
if not os.path.exists(os.path.join(tdir, "config.json")):
    torch.manual_seed(1)
    with torch.device(dev):
        m = MiniMaxH3Transformer3DModel(num_layers=LAYERS)
    keep = m._keep_in_fp32_modules
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n and n.endswith("weight") and p.ndim == 1:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "adaln" in n or "norm_out" in n:
                p.normal_(0, float(os.environ.get("ADALN_STD", "0.004")))
            else:
                p.normal_(0, 0.5 / p.shape[-1] ** 0.5)
            if not any(k in n.split(".") for k in keep):
                p.data = p.data.to(torch.bfloat16)
    m.save_pretrained(tdir)
    del m
m = MiniMaxH3Transformer3DModel.from_pretrained(tdir, torch_dtype=torch.bfloat16).to(dev).eval()
print("params", sum(p.numel() for p in m.parameters()) / 1e9, "G; F32:",
      sorted({n.rsplit(".", 1)[0] for n, p in m.named_parameters() if p.dtype == torch.float32}))

frames = align_num_frames(FRAMES, 17, 5)
nlat, naud = video_latent_num_frames(frames, 17, 5), audio_latent_num_frames(frames)
tags = torch.ones(NT, dtype=torch.long)
pos, ttags, vidx, aidx, tidx, ncv, nca = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
    tags, nlat, H // 16, W // 16, naud, (1, 2, 2), 2, 2, 0, ())
nv, na, nt = vidx.numel(), aidx.numel(), tidx.numel()
g = torch.Generator().manual_seed(7)
xv, xa, xt = (torch.randn(1, n, c, generator=g) for n, c in ((nv, 96), (na, 32), (nt, 5120)))
ts, tsi = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, ncv, nca, nt, 0.3, 0.55, 0.999, 1.0)
print("S", pos.shape, "video", nv, "audio", na, "text", nt, "timesteps", ts)
kw = dict(hidden_states=xv, audio_hidden_states=xa, encoder_hidden_states=xt.to(torch.bfloat16), timestep=ts,
          timestep_indices=tsi, token_tags=ttags, position_ids=pos, video_indices=vidx, audio_indices=aidx, text_indices=tidx)
kw = {k: v.to(dev) for k, v in kw.items()}
with torch.no_grad():
    m(**kw, return_dict=False)
    secs = []
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.time()
        ov, oa = m(**kw, return_dict=False)
        torch.cuda.synchronize()
        secs.append(time.time() - t)
    if os.environ.get("PROFILE"):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as pr:
            m(**kw, return_dict=False)
            torch.cuda.synchronize()
        print(pr.key_averages().table(sort_by="self_cuda_time_total", row_limit=18, max_name_column_width=50))
    # The same model in F32: the yardstick for both BF16 runs.
    f32 = None
    if os.environ.get("F32"):
        kw["encoder_hidden_states"] = xt.to(dev)
        ov32, oa32 = m.float()(**kw, return_dict=False)
        f32 = {"f32_v": ov32.cpu().float(), "f32_a": oa32.cpu().float()}
name = os.path.join(out, f"ref-{H}x{W}x{frames}")
save_file({"xv": xv, "xa": xa, "xt": xt, "ov": ov.float().cpu().contiguous(), "oa": oa.float().cpu().contiguous(), **(f32 or {})},
          name + ".safetensors")
meta = dict(height=H, width=W, frames=frames, nlat=nlat, naud=naud, nt=nt, S=int(pos.shape[-2]), layers=m.config.num_layers,
            secs=secs, peak_gib=torch.cuda.max_memory_allocated() / 2**30, diffusers=__import__("diffusers").__version__,
            torch=torch.__version__)
json.dump(meta, open(name + ".json", "w"))
print(json.dumps(meta))

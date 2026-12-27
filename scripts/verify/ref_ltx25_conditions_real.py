#!/usr/bin/env python3
"""Real-weight reference for diffusion/ltx25_conditions_real_test.go:
video conditions through LTX-2.5's two-stage recipe in diffusers 0.42.1
(Lightricks/LTX-2.5-Diffusers, gated; BF16 on CUDA, the distilled
transformer, no guidance): LTX2ConditionPipeline at half size with the
distilled sigmas, LTX2LatentUpsamplePipeline (latent_upsampler/), then
LTX2ConditionPipeline at full size from the upsampled latents and the
first pass's audio latents, STAGE_2_DISTILLED_SIGMA_VALUES, noise_scale
its first sigma, the same conditions re-encoded.

Conditions (drawn patterns, the integer formula frames() that the Go test
repeats, 300 x 420 sources): a 9-frame video at latent frame 0 (strength
0.8), a 9-frame video at latent frame 3 (strength 0.7) and an image at the
last latent frame (strength 1, CRF 0).

    python -I scripts/verify/ref_ltx25_conditions_real.py <out_dir> [repo or folder]

Environment: PROMPT, SIZE (WxH of the full size, default 768x512), FRAMES
(41), SEED (42). Writes <out_dir>/ref.safetensors: s<k>_noise,
s<k>_audio_noise (the packed draws: (1, F·h·w + K·h·w, 128) and (1, L,
128)), s<k>_step<i> / s<k>_astep<i> (the packed video and audio latents
after step i), s<k>_latents / s<k>_audio (the pass's de-normalised
output), upsampled; meta.json.
"""
import json, os, sys, time

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, LTX2LatentUpsamplePipeline
from diffusers.pipelines.ltx2 import pipeline_ltx2_condition as pc
from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "Lightricks/LTX-2.5-Diffusers"
W, H = map(int, os.environ.get("SIZE", "768x512").split("x"))
NF = int(os.environ.get("FRAMES", "41"))
SEED = int(os.environ.get("SEED", "42"))
PROMPT = os.environ.get("PROMPT", "A red ball rolls across a striped wooden floor toward a green cube, soft daylight.")
DISTILLED = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875]
STAGE2 = [0.909375, 0.725, 0.421875]
SH, SW = 300, 420
NONE = dict(guidance_scale=1.0, stg_scale=0.0, modality_scale=1.0, guidance_rescale=0.0, audio_guidance_scale=1.0,
            audio_stg_scale=0.0, audio_modality_scale=1.0, audio_guidance_rescale=0.0)
os.makedirs(out_dir, exist_ok=True)
local = repo if os.path.isdir(repo) else snapshot_download(repo, allow_patterns=[
    "model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "processor/*", "connectors/*",
    "transformer/*", "vae/*", "audio_vae/*", "vocoder/*", "duration_head/*", "latent_upsampler/*"])


def frames(n, k):  # drawn patterns: (n, SH, SW, 3) uint8
    f, y, x, c = np.meshgrid(np.arange(n), np.arange(SH), np.arange(SW), np.arange(3), indexing="ij")
    v = x * (7 + c) + y * (13 - 2 * c) + f * (11 + 5 * c) + ((x * y + 3 * k) % 7) * 9 + 40 * k
    return (v % 256).astype(np.uint8)


specs = [(frames(9, 0), 0, 0.8), (frames(9, 1), 3, 0.7), (frames(1, 2)[0], -1, 1.0)]
conds = [pc.LTX2VideoCondition(frames=a, index=i, strength=s, crf=0) for a, i, s in specs]

t0 = time.time()
pipe = pc.LTX2ConditionPipeline.from_pretrained(local, torch_dtype=torch.bfloat16, prompt_enhancer=None).to("cuda")
pipe.set_progress_bar_config(disable=True)
up = LTX2LatentUpsamplerModel.from_pretrained(local, subfolder="latent_upsampler", torch_dtype=torch.bfloat16).to("cuda")
ups = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=up)
sch = pipe.scheduler.config
assert not sch.get("use_dynamic_shifting") and sch.get("shift", 1.0) == 1.0, dict(sch)
load_s = time.time() - t0

draws, steps = [], []
orig_randn, orig_step = pc.randn_tensor, FlowMatchEulerDiscreteScheduler.step


def randn(*a, **k):
    x = orig_randn(*a, **k)
    draws.append(x.detach().float().cpu().clone())
    return x


def step(self, *a, **k):
    out = orig_step(self, *a, **k)
    steps.append((out[0] if isinstance(out, tuple) else out.prev_sample).detach().float().cpu().clone())
    return out


pc.randn_tensor, FlowMatchEulerDiscreteScheduler.step = randn, step
out = {}
common = dict(prompt=PROMPT, conditions=conds, num_frames=NF, frame_rate=24.0, max_sequence_length=1024,
              output_type="latent", return_dict=False, **NONE)
t0 = time.time()
with torch.no_grad():
    for k, (w, h, sig, extra) in enumerate([(W // 2, H // 2, DISTILLED, {}), (W, H, STAGE2, None)]):
        if extra is None:
            extra = dict(latents=out["upsampled"].to("cuda", torch.bfloat16), audio_latents=out["s0_audio"].to("cuda"),
                         noise_scale=STAGE2[0])
        draws.clear()
        steps.clear()
        lat, alat = pipe(width=w, height=h, num_inference_steps=len(sig), sigmas=sig,
                         generator=torch.Generator().manual_seed(SEED + k), **common, **extra)
        assert len(draws) == 2 and len(steps) == 2 * len(sig), (len(draws), len(steps))
        out[f"s{k}_noise"], out[f"s{k}_audio_noise"] = draws
        for i in range(len(sig)):
            out[f"s{k}_step{i}"], out[f"s{k}_astep{i}"] = steps[2 * i], steps[2 * i + 1]
        out[f"s{k}_latents"], out[f"s{k}_audio"] = lat.float().cpu(), alat.float().cpu()
        if k == 0:
            out["upsampled"] = ups(latents=lat, output_type="latent", return_dict=False)[0].float().cpu()
        print(f"stage {k + 1}: latents {tuple(lat.shape)}, draws {[tuple(d.shape) for d in draws]}", flush=True)
torch.cuda.synchronize()
gen_s = time.time() - t0
pc.randn_tensor, FlowMatchEulerDiscreteScheduler.step = orig_randn, orig_step
save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(out_dir, "ref.safetensors"))
json.dump(dict(repo=repo, prompt=PROMPT, width=W, height=H, frames=NF, seed=SEED, src_height=SH, src_width=SW,
               conditions=[dict(index=i, strength=s, frames=(a if a.ndim == 4 else a[None]).shape[0])
                           for a, i, s in specs], load_s=load_s, generate_s=gen_s,
               peak_gib=torch.cuda.max_memory_allocated() / 2**30),
          open(os.path.join(out_dir, "meta.json"), "w"), indent=1)

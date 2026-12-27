#!/usr/bin/env python3
"""Real-weight reference for diffusion/ltx25_dfr_real_test.go: LTX-2.5's
DFR recipe in diffusers 0.42.1 (Lightricks/LTX-2.5-Diffusers, gated; BF16
on CUDA, the distilled transformer), without the IC-LoRA: LTX2DFRPipeline
at half size (the distilled sigmas, an image at latent frame 0 and a
9-frame video at latent frame 3, slots on the padded canvas),
LTX2LatentUpsamplePipeline on the latents and the slots, LTX2DFRPipeline
at full size from them (STAGE_2 sigmas, the stage-1 latents as the
reference), then one LTX2DFRTemporalRefinePipeline round
(LTXEulerAncestralRFScheduler eta 0.5, temporal_latent_upsampler/).

Conditions are drawn patterns (the integer formula frames() that the Go
test repeats, 300 x 420 sources), CRF 0.

    python -I scripts/verify/ref_ltx25_dfr_real.py <out_dir> [repo or folder]

Environment: PROMPT, SIZE (WxH of the full size, default 768x512), FRAMES
(41), SEED (42). Writes <out_dir>/ref.safetensors: s<k>_noise /
s<k>_anoise (stage k's draws, packed), s<k>_step<i> / s<k>_astep<i> (the
packed sequence and audio after step i), s<k>_latents / s<k>_keyframes /
s<k>_audio (de-normalised outputs), upv / upk (upsampled), r_t<j>_noise,
r_t<j>_n<i> (tile j's sequence draw and its ancestral draws),
r_t<j>_step<i>, r_latents / r_keyframes; meta.json.
"""
import json, os, sys, time

import numpy as np
import torch
from diffusers import LTX2LatentUpsamplePipeline, LTXEulerAncestralRFScheduler
from diffusers.pipelines.ltx2 import pipeline_ltx2_dfr as dfr
from diffusers.pipelines.ltx2 import pipeline_ltx2_dfr_temporal_refine as tdfr
from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
from diffusers.schedulers import scheduling_ltx_euler_ancestral_rf as anc
from huggingface_hub import hf_hub_download, snapshot_download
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
os.makedirs(out_dir, exist_ok=True)
if os.path.isdir(repo):
    local = repo
else:  # the transformer's shards the index names (the folder holds two sets)
    idx = hf_hub_download(repo, "transformer/diffusion_pytorch_model.safetensors.index.json")
    shards = sorted(set(json.load(open(idx))["weight_map"].values()))
    local = snapshot_download(repo, allow_patterns=[
        "model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "processor/*", "connectors/*",
        "transformer/*.json", "vae/*", "audio_vae/*", "vocoder/*", "duration_head/*", "latent_upsampler/*",
        "temporal_latent_upsampler/*"] + ["transformer/" + s for s in shards])


def frames(n, k):  # drawn patterns: (n, SH, SW, 3) uint8
    f, y, x, c = np.meshgrid(np.arange(n), np.arange(SH), np.arange(SW), np.arange(3), indexing="ij")
    v = x * (7 + c) + y * (13 - 2 * c) + f * (11 + 5 * c) + ((x * y + 3 * k) % 7) * 9 + 40 * k
    return (v % 256).astype(np.uint8)


specs = [(frames(1, 0)[0], 0, 1.0), (frames(9, 1), 3, 0.7)]
conds = [LTX2VideoCondition(frames=a, index=i, strength=s, crf=0) for a, i, s in specs]

t0 = time.time()
pipe = dfr.LTX2DFRPipeline.from_pretrained(local, torch_dtype=torch.bfloat16, prompt_enhancer=None).to("cuda")
pipe.set_progress_bar_config(disable=True)
up = LTX2LatentUpsamplerModel.from_pretrained(local, subfolder="latent_upsampler", torch_dtype=torch.bfloat16).to("cuda")
tup = LTX2LatentUpsamplerModel.from_pretrained(local, subfolder="temporal_latent_upsampler",
                                               torch_dtype=torch.bfloat16).to("cuda")
ups = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=up)
ups.set_progress_bar_config(disable=True)
tpipe = tdfr.LTX2DFRTemporalRefinePipeline(scheduler=LTXEulerAncestralRFScheduler(eta=0.5), vae=pipe.vae,
                                           audio_vae=pipe.audio_vae, text_encoder=pipe.text_encoder,
                                           tokenizer=pipe.tokenizer, connectors=pipe.connectors,
                                           transformer=pipe.transformer, vocoder=pipe.vocoder,
                                           temporal_latent_upsampler=tup)
tpipe.set_progress_bar_config(disable=True)
for p in (pipe, tpipe):
    p._callback_tensor_inputs = ["latents", "prompt_embeds", "audio_latents"]
sch = pipe.scheduler.config
assert not sch.get("use_dynamic_shifting") and sch.get("shift", 1.0) == 1.0, dict(sch)
load_s = time.time() - t0

draws, steps = [], []
orig = {mod: mod.randn_tensor for mod in (dfr, tdfr, anc)}


def capture(mod):
    def f(*a, **k):
        t = orig[mod](*a, **k)
        draws.append(t.detach().float().cpu().clone())
        return t
    return f


for mod in orig:
    mod.randn_tensor = capture(mod)


def on_step(pipe_, i, t, kw):
    steps.append((kw["latents"].detach().float().cpu().clone(), kw["audio_latents"].detach().float().cpu().clone()))
    return {}


out = {}
meta = dict(repo=repo, prompt=PROMPT, width=W, height=H, frames=NF, seed=SEED, src_height=SH, src_width=SW,
            conditions=[dict(index=i, strength=s, frames=(a if a.ndim == 4 else a[None]).shape[0]) for a, i, s in specs])
common = dict(prompt=PROMPT, conditions=conds, frame_rate=24.0, max_sequence_length=1024, output_type="latent",
              callback_on_step_end=on_step, callback_on_step_end_tensor_inputs=["latents", "audio_latents"])
t0 = time.time()
with torch.no_grad():
    for k, (w, h, sig, extra) in enumerate([(W // 2, H // 2, DISTILLED, {}), (W, H, STAGE2, None)]):
        if extra is None:
            extra = dict(latents=out["upv"].to("cuda", torch.bfloat16), audio_latents=out["s0_audio"].to("cuda"),
                         keyframes_latents=out["upk"].to("cuda", torch.bfloat16),
                         keyframe_positions=meta["s0_positions"],
                         reference_latents=out["s0_latents"].to("cuda", torch.bfloat16), noise_scale=STAGE2[0])
        draws.clear()
        steps.clear()
        o = pipe(width=w, height=h, num_frames=NF, sigmas=sig, generator=torch.Generator().manual_seed(SEED + k),
                 **common, **extra)
        assert len(draws) == 2 and len(steps) == len(sig), (len(draws), len(steps))
        out[f"s{k}_noise"], out[f"s{k}_anoise"] = draws
        for i, (v, a) in enumerate(steps):
            out[f"s{k}_step{i}"], out[f"s{k}_astep{i}"] = v, a
        out[f"s{k}_latents"], out[f"s{k}_keyframes"], out[f"s{k}_audio"] = (o.frames.float().cpu(),
                                                                          o.keyframes.float().cpu(),
                                                                          o.audio.float().cpu())
        meta[f"s{k}_positions"] = o.keyframe_positions
        if k == 0:
            out["upv"] = ups(latents=o.frames, output_type="latent", return_dict=False)[0].float().cpu()
            out["upk"] = ups(latents=o.keyframes, output_type="latent", return_dict=False)[0].float().cpu()
        print(f"stage {k + 1}: latents {tuple(o.frames.shape)}, slots {o.keyframe_positions}, "
              f"draws {[tuple(d.shape) for d in draws]}", flush=True)
    ratio = pipe.vae.temporal_compression_ratio
    canvas = (out["s1_latents"].shape[2] - 1) * ratio + 1
    meta["canvas"] = canvas
    draws.clear()
    steps.clear()
    o3 = tpipe(latents=out["s1_latents"].to("cuda", torch.bfloat16),
               keyframes_latents=out["s1_keyframes"].to("cuda", torch.bfloat16),
               keyframe_positions=meta["s1_positions"], audio_latents=out["s0_audio"].to("cuda"), num_frames=canvas,
               height=H, width=W, source_seconds=canvas / 24.0, condition_num_frames=NF,
               generator=torch.Generator().manual_seed(SEED + 2), **common)
    nt = len(draws) // 4
    assert len(draws) == 4 * nt and len(steps) == 4 * nt, (len(draws), len(steps))
    for j in range(nt):
        out[f"r_t{j}_noise"] = draws[4 * j]
        for i in range(3):
            out[f"r_t{j}_n{i}"] = draws[4 * j + 1 + i]
        for i in range(4):
            out[f"r_t{j}_step{i}"] = steps[4 * j + i][0]
    out["r_latents"], out["r_keyframes"] = o3.frames.float().cpu(), o3.keyframes.float().cpu()
    meta["r_positions"], meta["r_tiles"] = o3.keyframe_positions, nt
    print(f"round: latents {tuple(o3.frames.shape)}, keyframes {o3.keyframe_positions}, {nt} tiles", flush=True)
torch.cuda.synchronize()
meta["generate_s"], meta["load_s"] = time.time() - t0, load_s
meta["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
for mod in orig:
    mod.randn_tensor = orig[mod]
save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(out_dir, "ref.safetensors"))
json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)

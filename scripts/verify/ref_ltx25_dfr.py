#!/usr/bin/env python3
"""Tiny LTX-2.5 DFR recipe (diffusers 0.42.1 LTX2DFRPipeline and
LTX2DFRTemporalRefinePipeline, CPU, F32) for TestLTX25DFRTinyMatchesDiffusers
and the layout cases of TestLTX25DFRLayoutMatchesDiffusers.

The recipe of diffusers' LTX-2 docs at tiny sizes (VAE x8 spatial, x4
temporal: 12- and 16-frame segments), without the IC-LoRA: 21 frames
(canvas 25, slots at 12 and 24) with an image at latent frame 0 and a
5-frame video at latent frame 3 (strength 0.7), drawn patterns (the
integer formula frames() that the Go test repeats); stage 1 at 32 x 32
(3 sigmas), LTX2LatentUpsamplePipeline on the latents and the slots, stage
2 at 64 x 64 from them (STAGE_2 sigmas, the stage-1 latents as the
reference), one temporal refine round (LTXEulerAncestralRFScheduler eta
0.5, two tiles), then the spatial epilogue at 128 x 128: the round's
latents upsampled, its keyframes rebuilt through RGB
(rebuild_epilogue_keyframes), epilogue_tiles cut on the round's seams,
guidance keyframes pinned, audio frozen, two sigmas. Every draw is
captured. The tiny transformer's keyframes_abs_pos_embedding (zeros) is
set to a random vector and the transformer saved with the outputs.

    python -I scripts/verify/ref_ltx25_dfr.py <ltx2.3-tiny-pipe> <ltx2.5-tiny-transformer> <ltx25-tiny-pipe> \
        <latent_upsampler> <temporal_upsampler> <out_dir>

Writes <out_dir>/ltx25-dfr.safetensors, ltx25-dfr.json and
ltx25-dfr-transformer/.
"""
import json, os, sys

import numpy as np
import torch
from diffusers import (AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, FlowMatchEulerDiscreteScheduler,
                       LTX2VideoTransformer3DModel, LTXEulerAncestralRFScheduler)
from diffusers.pipelines.ltx2 import LTX2LatentUpsamplePipeline, LTX2TextConnectors
from diffusers.pipelines.ltx2 import dfr_layout as lay
from diffusers.pipelines.ltx2 import pipeline_ltx2_dfr as dfr
from diffusers.pipelines.ltx2 import pipeline_ltx2_dfr_temporal_refine as tdfr
from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE
from diffusers.schedulers import scheduling_ltx_euler_ancestral_rf as anc
from safetensors.torch import save_file
from transformers import Gemma4UnifiedForConditionalGeneration

src23, src25t, pipe25, up_dir, tup_dir, out_dir = sys.argv[1:7]
os.makedirs(out_dir, exist_ok=True)

te = Gemma4UnifiedForConditionalGeneration.from_pretrained(os.path.join(pipe25, "text_encoder")).eval()
conn = LTX2TextConnectors.from_pretrained(os.path.join(src23, "connectors")).eval()
tr = LTX2VideoTransformer3DModel.from_pretrained(src25t).eval()
assert tr.config.use_keyframes_abs_pos_embedding
with torch.no_grad():
    tr.keyframes_abs_pos_embedding.copy_(torch.randn(tr.keyframes_abs_pos_embedding.shape,
                                                     generator=torch.Generator().manual_seed(3)) * 0.5)
tr.save_pretrained(os.path.join(out_dir, "ltx25-dfr-transformer"))
vae = AutoencoderKLLTX2Video.from_pretrained(os.path.join(src23, "vae")).eval()
avae = AutoencoderKLLTX2Audio.from_pretrained(os.path.join(src23, "audio_vae"), low_cpu_mem_usage=False).eval()
voc = LTX2VocoderWithBWE.from_pretrained(os.path.join(src23, "vocoder")).eval()
sch = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(src23, "scheduler"))
up = LTX2LatentUpsamplerModel.from_pretrained(up_dir).eval()
tup = LTX2LatentUpsamplerModel.from_pretrained(tup_dir).eval()
pipe = dfr.LTX2DFRPipeline(scheduler=sch, vae=vae, audio_vae=avae, text_encoder=te, tokenizer=None,
                           connectors=conn, transformer=tr, vocoder=voc)
tpipe = tdfr.LTX2DFRTemporalRefinePipeline(scheduler=LTXEulerAncestralRFScheduler(eta=0.5), vae=vae, audio_vae=avae,
                                           text_encoder=te, tokenizer=None, connectors=conn, transformer=tr,
                                           vocoder=voc, temporal_latent_upsampler=tup)
ups = LTX2LatentUpsamplePipeline(vae=vae, latent_upsampler=up)
for p in (pipe, tpipe, ups):
    p.set_progress_bar_config(disable=True)
assert not sch.config.use_dynamic_shifting and sch.config.shift == 1.0

L = 16
ids = [2, 117, 35, 240, 88, 61, 7, 199, 12, 150]
x = torch.zeros(1, L, dtype=torch.long)
m = torch.zeros(1, L, dtype=torch.long)
x[0, L - len(ids):] = torch.tensor(ids)
m[0, L - len(ids):] = 1
with torch.no_grad():
    hs = te(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states
pe, pm = torch.stack(hs, dim=-1).flatten(2, 3), m

H, W, FPS, FRAMES = 64, 64, 24.0, 21
SH, SW = 40, 56
S1 = [1.0, 0.909375, 0.421875]
S2 = [0.909375, 0.725, 0.421875]
SE = [0.909375, 0.421875]


def frames(n, k):  # drawn patterns: (n, SH, SW, 3) uint8
    f, y, xx, c = np.meshgrid(np.arange(n), np.arange(SH), np.arange(SW), np.arange(3), indexing="ij")
    v = xx * (7 + c) + y * (13 - 2 * c) + f * (11 + 5 * c) + ((xx * y + 3 * k) % 7) * 9 + 40 * k
    return (v % 256).astype(np.uint8)


specs = [(frames(1, 0)[0], 0, 1.0), (frames(5, 1), 3, 0.7)]
conds = [LTX2VideoCondition(frames=a, index=i, strength=s, crf=0) for a, i, s in specs]

drawn = []
orig = {mod: mod.randn_tensor for mod in (dfr, tdfr, anc)}


def capture(mod):
    def f(*a, **k):
        t = orig[mod](*a, **k)
        drawn.append(t.detach().clone())
        return t
    return f


for mod in orig:
    mod.randn_tensor = capture(mod)

out = {}
meta = {"ids": ids, "L": L, "height": H, "width": W, "fps": FPS, "frames": FRAMES, "src_height": SH,
        "src_width": SW, "s1_sigmas": S1, "s2_sigmas": S2, "se_sigmas": SE,
        "conditions": [{"index": i, "strength": s, "frames": (a if a.ndim == 4 else a[None]).shape[0]}
                       for a, i, s in specs]}
common = dict(prompt_embeds=pe, prompt_attention_mask=pm, max_sequence_length=L, output_type="latent",
              return_dict=True)
with torch.no_grad():
    drawn.clear()
    o1 = pipe(conditions=conds, height=H // 2, width=W // 2, num_frames=FRAMES, frame_rate=FPS, sigmas=S1,
              generator=torch.Generator().manual_seed(42), **common)
    assert len(drawn) == 2, [tuple(d.shape) for d in drawn]
    out["s1_noise"], out["s1_anoise"] = drawn
    out["s1_latents"], out["s1_keyframes"], out["s1_audio"] = o1.frames, o1.keyframes, o1.audio
    meta["s1_positions"] = o1.keyframe_positions
    upv = ups(latents=o1.frames, output_type="latent", return_dict=False)[0]
    upk = ups(latents=o1.keyframes, output_type="latent", return_dict=False)[0]
    out["upv"], out["upk"] = upv, upk

    drawn.clear()
    o2 = pipe(conditions=conds, latents=upv, audio_latents=o1.audio, keyframes_latents=upk,
              keyframe_positions=o1.keyframe_positions, reference_latents=o1.frames, height=H, width=W,
              num_frames=FRAMES, frame_rate=FPS, noise_scale=S2[0], sigmas=S2,
              generator=torch.Generator().manual_seed(7), **common)
    assert len(drawn) == 2, [tuple(d.shape) for d in drawn]
    out["s2_noise"], out["s2_anoise"] = drawn
    out["s2_latents"], out["s2_keyframes"], out["s2_audio"] = o2.frames, o2.keyframes, o2.audio
    meta["s2_positions"] = o2.keyframe_positions

    ratio = vae.temporal_compression_ratio
    canvas = (o2.frames.shape[2] - 1) * ratio + 1
    meta["canvas"] = canvas
    out["r_temporal_up"] = tup(o2.frames)  # the temporal upsampler on the raw canvas
    drawn.clear()
    o3 = tpipe(latents=o2.frames, keyframes_latents=o2.keyframes, keyframe_positions=o2.keyframe_positions,
               audio_latents=o1.audio, conditions=conds, height=H, width=W, num_frames=canvas, frame_rate=FPS,
               source_seconds=canvas / FPS, condition_num_frames=FRAMES, generator=torch.Generator().manual_seed(11),
               **common)
    tiles = lay.temporal_tile_plan([2 * p for p in o2.keyframe_positions], 2 * (canvas - 1) + 1, 2, ratio)
    per = 1 + 3  # the tile's sequence, then an ancestral draw per step but the last
    assert len(drawn) == per * len(tiles), len(drawn)
    for k in range(len(tiles)):
        out[f"r_tile{k}_noise"] = drawn[per * k]
        for i in range(3):
            out[f"r_tile{k}_step{i}_noise"] = drawn[per * k + 1 + i]
    out["r_latents"], out["r_keyframes"] = o3.frames, o3.keyframes
    meta["r_positions"] = o3.keyframe_positions
    meta["r_tiles"] = [dict(start=t.interval.start, end=t.interval.end, left=t.interval.left_ramp,
                            anchors=list(t.anchors), slots=list(t.slots)) for t in tiles]

    refined = (o3.frames.shape[2] - 1) * ratio + 1
    eup = ups(latents=o3.frames, output_type="latent", return_dict=False)[0]
    ekf = pipe.rebuild_epilogue_keyframes(o3.keyframes, decode_timestep=0.0, decode_noise_scale=0.0, seed=0,
                                          device=eup.device, dtype=torch.float32)
    sr = vae.spatial_compression_ratio
    etiles = lay.epilogue_tiles(((refined - 1) // ratio + 1, 2 * H // sr, 2 * W // sr), 2,
                                [lay.pixel_to_latent_index(2 * p, ratio) for p in o2.keyframe_positions])
    meta["refined"] = refined
    meta["ep_seams"] = [lay.pixel_to_latent_index(2 * p, ratio) for p in o2.keyframe_positions]
    out["ep_upv"], out["ep_keyframes"] = eup, ekf
    drawn.clear()
    o4 = pipe(conditions=conds, latents=eup, audio_latents=o1.audio, generate_slots=False,
              guidance_keyframe_latents=ekf, guidance_keyframe_positions=o3.keyframe_positions,
              reference_latents=o3.frames, height=2 * H, width=2 * W, num_frames=refined, frame_rate=2 * FPS,
              noise_scale=SE[0], sigmas=SE, freeze_audio=True, video_tiles=etiles,
              generator=torch.Generator().manual_seed(13), **common)
    assert len(drawn) == 2, [tuple(d.shape) for d in drawn]
    out["ep_noise"], out["ep_anoise"] = drawn
    out["ep_latents"], out["ep_audio"] = o4.frames, o4.audio

for mod in orig:
    mod.randn_tensor = orig[mod]

# Layout cases.
cases = {"canvas": [], "temporal": [], "epilogue": []}
for r in (4, 8):
    for n in (9, 13, 17, 21, 25, 41, 49, 81, 97, 121, 161, 241):
        if (n - 1) % r == 0 and n - 1 >= r:
            c, s, pos = lay.resolve_canvas(n, r)
            cases["canvas"].append(dict(frames=n, ratio=r, canvas=c, segment=s, positions=pos))
for seams, n, k, r in [([48, 96, 144, 192, 240], 241, 2, 8), ([48, 96, 144, 192, 240], 241, 4, 8),
                       ([96, 192, 288, 384, 480], 481, 4, 8), ([24, 48], 49, 2, 4), ([64, 128, 192], 193, 2, 8)]:
    cases["temporal"].append(dict(seams=seams, frames=n, tiles=k, ratio=r, plan=[
        dict(start=t.interval.start, end=t.interval.end, left=t.interval.left_ramp, pixel_start=t.pixel_start,
             pixel_end=t.pixel_end, anchors=list(t.anchors), slots=list(t.slots))
        for t in lay.temporal_tile_plan(seams, n, k, r)]))
for shape, k, seams in [((13, 16, 16), 2, [6, 12]), ((25, 34, 60), 2, [12]), ((13, 10, 40), 4, [3, 6, 9, 12]),
                        ((31, 68, 120), 4, [6, 12, 18, 24, 30]), ((9, 20, 20), 2, [8])]:
    ts = lay.epilogue_tiles(shape, k, seams)
    plan = []
    for t in ts:
        wt = t.blend_weight.double()
        d = dict(f=[t.frames.start, t.frames.stop], h=[t.heights.start, t.heights.stop],
                 w=[t.widths.start, t.widths.stop], sum=wt.sum().item(), sumsq=(wt * wt).sum().item())
        if shape[0] * shape[1] * shape[2] < 10000:  # the full window for the small canvases only
            d["weight"] = [round(v, 8) for v in t.blend_weight.flatten().tolist()]
        plan.append(d)
    cases["epilogue"].append(dict(shape=list(shape), tiles=k, seams=seams, plan=plan))
meta["layout"] = cases

save_file({k: v.detach().float().contiguous() for k, v in out.items()}, os.path.join(out_dir, "ltx25-dfr.safetensors"))
json.dump(meta, open(os.path.join(out_dir, "ltx25-dfr.json"), "w"))
print({k: tuple(v.shape) for k, v in out.items()})
print({k: meta[k] for k in ("s1_positions", "s2_positions", "r_positions", "canvas", "refined", "r_tiles")})

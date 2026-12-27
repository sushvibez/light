#!/usr/bin/env python3
"""Tiny LTX-2.5 video conditions in the two-stage recipe (diffusers 0.42.1
LTX2ConditionPipeline, CPU, F32) for
TestLTX25ConditionsTwoStageTinyMatchesDiffusers.

Three conditions, none at the clip's size (40 x 72 drawn sources, the
integer formula frames() that the Go test repeats: scaled to cover and
centre-cropped, up at full size, down at half): a 5-frame video
at latent index 0 (strength 0.8: it replaces the first two latent frames,
which run at t·0.2 and are blended toward it), a 7-frame video at index 2
(trimmed to 5 frames, two appended latent frames with their own
positions, strength 0.7) and an image at index -1 (strength 1, CRF 0).
The recipe: the pipeline at half size (2 steps, CFG / STG / modality
guidance with rescaling), LTX2LatentUpsamplePipeline with the tiny 2x
upsampler, then the pipeline again at full size from the upsampled latents
and the first pass's audio latents with the same conditions re-encoded,
STAGE_2_DISTILLED_SIGMA_VALUES unshifted, noise_scale its first sigma, no
guidance. The noise is captured from the pipeline's own draws.

Uses the tiny pipe ref_ltx25.py writes (text encoder, duration head) with
ltx2.3-tiny-pipe's connectors, VAE, audio VAE, vocoder and scheduler,
ltx2.5-tiny-transformer and ltx2-tiny-pipe's latent_upsampler.

    python -I scripts/verify/ref_ltx25_conditions.py <ltx2.3-tiny-pipe> <ltx2.5-tiny-transformer> <ltx25-tiny-pipe> <latent_upsampler> <out.json>
"""
import json, os, sys

import numpy as np
import torch
from diffusers import (AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, FlowMatchEulerDiscreteScheduler,
                       LTX2VideoTransformer3DModel)
from diffusers.pipelines.ltx2 import LTX2LatentUpsamplePipeline, LTX2TextConnectors
from diffusers.pipelines.ltx2 import pipeline_ltx2_condition as pc
from diffusers.pipelines.ltx2.duration_head import LTX2DurationHead
from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE
from transformers import Gemma4UnifiedForConditionalGeneration

src23, src25t, pipe25, up_dir, out_json = sys.argv[1:6]

te = Gemma4UnifiedForConditionalGeneration.from_pretrained(os.path.join(pipe25, "text_encoder")).eval()
dh = LTX2DurationHead.from_pretrained(os.path.join(pipe25, "duration_head")).eval()
conn = LTX2TextConnectors.from_pretrained(os.path.join(src23, "connectors")).eval()
tr = LTX2VideoTransformer3DModel.from_pretrained(src25t).eval()
vae = AutoencoderKLLTX2Video.from_pretrained(os.path.join(src23, "vae")).eval()
avae = AutoencoderKLLTX2Audio.from_pretrained(os.path.join(src23, "audio_vae"), low_cpu_mem_usage=False).eval()
voc = LTX2VocoderWithBWE.from_pretrained(os.path.join(src23, "vocoder")).eval()
sch = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(src23, "scheduler"))
up = LTX2LatentUpsamplerModel.from_pretrained(up_dir).eval()
pipe = pc.LTX2ConditionPipeline(scheduler=sch, vae=vae, audio_vae=avae, text_encoder=te, tokenizer=None,
                                connectors=conn, transformer=tr, vocoder=voc, duration_head=dh)
assert not sch.config.use_dynamic_shifting and sch.config.shift == 1.0, "stage 2 runs its sigmas unshifted"

L = 16
ids = [2, 117, 35, 240, 88, 61, 7, 199, 12, 150]
neg = [2, 5, 77]


def embeds(tok):
    x = torch.zeros(1, L, dtype=torch.long)
    m = torch.zeros(1, L, dtype=torch.long)
    x[0, L - len(tok):] = torch.tensor(tok)
    m[0, L - len(tok):] = 1
    with torch.no_grad():
        hs = te(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states
    return torch.stack(hs, dim=-1).flatten(2, 3), m


pe, pm = embeds(ids)
ne, nm = embeds(neg)

W, H, FPS, STEPS, MOTION, FRAMES = 128, 64, 24.0, 2, 0.5, 17
SH, SW = 40, 72
STAGE2 = [0.909375, 0.725, 0.421875]


def frames(n, k):  # drawn patterns: (n, SH, SW, 3) uint8
    f, y, x, c = np.meshgrid(np.arange(n), np.arange(SH), np.arange(SW), np.arange(3), indexing="ij")
    v = x * (7 + c) + y * (13 - 2 * c) + f * (11 + 5 * c) + ((x * y + 3 * k) % 7) * 9 + 40 * k
    return (v % 256).astype(np.uint8)


specs = [(frames(5, 0), 0, 0.8), (frames(7, 1), 2, 0.7), (frames(1, 2)[0], -1, 1.0)]
conds = [pc.LTX2VideoCondition(frames=a, index=i, strength=s, crf=0) for a, i, s in specs]

drawn = []
orig = pc.randn_tensor


def capture(*a, **k):
    t = orig(*a, **k)
    drawn.append(t.clone())
    return t


pc.randn_tensor = capture
common = dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
              num_frames=FRAMES, frame_rate=FPS, motion_speed=MOTION, max_sequence_length=L, return_dict=False)
guide = dict(guidance_scale=3.0, stg_scale=1.0, audio_stg_scale=1.0, spatio_temporal_guidance_blocks=[1],
             modality_scale=3.0, audio_guidance_scale=7.0, audio_modality_scale=3.0, guidance_rescale=0.7,
             audio_guidance_rescale=0.7)
none = dict(guidance_scale=1.0, stg_scale=0.0, audio_stg_scale=0.0, modality_scale=1.0, audio_guidance_scale=1.0,
            audio_modality_scale=1.0, guidance_rescale=0.0, audio_guidance_rescale=0.0)
with torch.no_grad():
    lat1, alat1 = pipe(conditions=conds, height=H // 2, width=W // 2, num_inference_steps=STEPS, output_type="latent",
                       generator=torch.Generator().manual_seed(42), **guide, **common)
    upl = LTX2LatentUpsamplePipeline(vae=vae, latent_upsampler=up)(latents=lat1, output_type="latent",
                                                                     return_dict=False)[0]
    d1 = len(drawn)
    lat2, alat2 = pipe(conditions=conds, height=H, width=W, latents=upl, audio_latents=alat1,
                       num_inference_steps=len(STAGE2), sigmas=STAGE2, noise_scale=STAGE2[0], output_type="latent",
                       generator=torch.Generator().manual_seed(7), **none, **common)
pc.randn_tensor = orig
assert d1 == 2 and len(drawn) == 4, [tuple(d.shape) for d in drawn]

F = (FRAMES - 1) // 4 + 1
KF = 2 + 1  # appended latent frames: the trimmed video's two, the image's one


def split(vn, h, w):
    S = F * h * w
    assert vn.shape == (1, S + KF * h * w, 8), vn.shape
    return vn[:, :S].reshape(1, F, h, w, 8).permute(0, 4, 1, 2, 3), vn[:, S:]


def unpack_audio(an):
    A = an.shape[1]
    return an.reshape(1, A, 4, 4).permute(0, 2, 1, 3)


n1, k1 = split(drawn[0], H // 16, W // 16)
n2, k2 = split(drawn[2], H // 8, W // 8)
print("stage 1", tuple(lat1.shape), "upsampled", tuple(upl.shape), "stage 2", tuple(lat2.shape),
      "audio", tuple(alat2.shape))

f = lambda t: [round(v, 7) for v in t.flatten().tolist()]


def arr(t):
    return {"shape": list(t.shape), "data": f(t)}


json.dump({"ids": ids, "neg": neg, "L": L, "steps": STEPS, "height": H, "width": W, "fps": FPS,
           "motion_speed": MOTION, "frames": FRAMES, "audio_frames": drawn[1].shape[1], "stage2_sigmas": STAGE2,
           "src_height": SH, "src_width": SW,
           "conditions": [{"index": i, "strength": s, "frames": (a if a.ndim == 4 else a[None]).shape[0]}
                          for a, i, s in specs],
           "noise1": f(n1), "keyframe_noise1": f(k1), "audio_noise1": f(unpack_audio(drawn[1])),
           "noise2": f(n2), "keyframe_noise2": f(k2), "audio_noise2": f(unpack_audio(drawn[3])),
           "stage1": arr(lat1), "stage1_audio": arr(alat1), "upsampled": arr(upl),
           "latents": arr(lat2), "audio_latents": arr(alat2)}, open(out_json, "w"))

#!/usr/bin/env python3
"""Tiny LTX-2.5 keyframe reference (diffusers 0.42.1 LTX2ConditionPipeline,
CPU, F32) for TestLTX25KeyframesTinyMatchesDiffusers.

Keyframes are image conditions at latent indices > 0: each is VAE-encoded
(mode), normalised and appended to the noisy sequence as extra tokens with
their own RoPE positions (the keyframe's pixel frame, a one-frame extent,
no causal shift, over frame_rate / motion_speed), a per-token timestep
t·(1 − strength), and the x0 prediction blended toward the clean latent by
strength before each Euler step; the extra tokens are dropped at the end.
The scheduler's shift counts them. Two keyframes: the last latent frame
(index -1, strength 1) and latent frame 2 (strength 0.6), images already
at the target size, CRF 0 (no H.264 round trip). The noise is captured
from the pipeline's own draws.

Uses the tiny pipe ref_ltx25.py writes (text encoder, duration head) with
ltx2.3-tiny-pipe's connectors, VAE, audio VAE, vocoder and scheduler and
ltx2.5-tiny-transformer.

    python scripts/verify/ref_ltx25_keyframes.py <ltx2.3-tiny-pipe> <ltx2.5-tiny-transformer> <ltx25-tiny-pipe> <out.json>
"""
import json, os, sys

import numpy as np
import torch
from diffusers import (AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, FlowMatchEulerDiscreteScheduler,
                       LTX2VideoTransformer3DModel)
from diffusers.pipelines.ltx2 import LTX2TextConnectors
from diffusers.pipelines.ltx2 import pipeline_ltx2_condition as pc
from diffusers.pipelines.ltx2.duration_head import LTX2DurationHead
from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE
from transformers import Gemma4UnifiedForConditionalGeneration

src23, src25t, pipe25, out_json = sys.argv[1:5]

te = Gemma4UnifiedForConditionalGeneration.from_pretrained(os.path.join(pipe25, "text_encoder")).eval()
dh = LTX2DurationHead.from_pretrained(os.path.join(pipe25, "duration_head")).eval()
conn = LTX2TextConnectors.from_pretrained(os.path.join(src23, "connectors")).eval()
tr = LTX2VideoTransformer3DModel.from_pretrained(src25t).eval()
vae = AutoencoderKLLTX2Video.from_pretrained(os.path.join(src23, "vae")).eval()
avae = AutoencoderKLLTX2Audio.from_pretrained(os.path.join(src23, "audio_vae"), low_cpu_mem_usage=False).eval()
voc = LTX2VocoderWithBWE.from_pretrained(os.path.join(src23, "vocoder")).eval()
sch = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(src23, "scheduler"))
pipe = pc.LTX2ConditionPipeline(scheduler=sch, vae=vae, audio_vae=avae, text_encoder=te, tokenizer=None,
                                connectors=conn, transformer=tr, vocoder=voc, duration_head=dh)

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

W, H, FPS, STEPS, MOTION, FRAMES = 64, 32, 24.0, 2, 0.5, 17
rng = np.random.default_rng(3)
imgs = [rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8) for _ in range(2)]
conds = [pc.LTX2VideoCondition(frames=imgs[0], index=-1, strength=1.0, crf=0),
         pc.LTX2VideoCondition(frames=imgs[1], index=2, strength=0.6, crf=0)]

drawn = []
orig = pc.randn_tensor


def capture(*a, **k):
    t = orig(*a, **k)
    drawn.append(t.clone())
    return t


pc.randn_tensor = capture
kw = dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
          height=H, width=W, num_frames=FRAMES, frame_rate=FPS, motion_speed=MOTION, num_inference_steps=STEPS,
          guidance_scale=3.0, stg_scale=1.0, audio_stg_scale=1.0, spatio_temporal_guidance_blocks=[1],
          modality_scale=3.0, audio_guidance_scale=7.0, audio_modality_scale=3.0, guidance_rescale=0.7,
          audio_guidance_rescale=0.7, max_sequence_length=L, return_dict=False)
with torch.no_grad():
    lat, alat = pipe(conditions=conds, output_type="latent", generator=torch.Generator().manual_seed(42), **kw)
pc.randn_tensor = orig

F, h, w = (FRAMES - 1) // 4 + 1, H // 8, W // 8
S = F * h * w
assert len(drawn) == 2, [tuple(d.shape) for d in drawn]
vn, an = drawn
assert vn.shape == (1, S + 2 * h * w, 8), vn.shape
A = an.shape[1]
noise = vn[:, :S].reshape(1, F, h, w, 8).permute(0, 4, 1, 2, 3)
kf_noise = vn[:, S:]
anoise = an.reshape(1, A, 4, 4).permute(0, 2, 1, 3)
assert torch.equal(pipe._pack_audio_latents(anoise), an)
print("latents", tuple(lat.shape), "audio", tuple(alat.shape), "keyframe noise", tuple(kf_noise.shape))

f = lambda t: [round(v, 7) for v in t.flatten().tolist()]


def arr(t):
    return {"shape": list(t.shape), "data": f(t)}


json.dump({"ids": ids, "neg": neg, "L": L, "steps": STEPS, "height": H, "width": W, "fps": FPS,
           "motion_speed": MOTION, "frames": FRAMES, "audio_frames": A,
           "keyframes": [{"index": c.index, "strength": c.strength, "rgb": imgs[i].flatten().tolist()}
                         for i, c in enumerate(conds)],
           "noise": f(noise), "keyframe_noise": f(kf_noise), "audio_noise": f(anoise),
           "latents": arr(lat), "audio_latents": arr(alat)}, open(out_json, "w"))

#!/usr/bin/env python3
"""Tiny LTX-2.3 distilled-recipe reference (diffusers 0.42.1, CPU, F32) for
TestLTX23DistilledTinyMatchesDiffusers (diffusion/ltx2_23_test.go): the
pipeline ref_ltx2_23.py saved (testdata/ltx2.3-tiny-pipe), run as the
real check runs the distilled checkpoint (ref_ltx2_23_real.py): all 8
DISTILLED_SIGMA_VALUES passed as sigmas= to a scheduler without shifting,
no guidance (CFG, STG and modality guidance off, no rescale). Records the
packed video and audio latents after every step (step<i>, audio_step<i>),
the scheduler's sigmas and timesteps, and the final latents.

    python -I scripts/verify/ref_ltx2_23_distilled.py <ltx2.3-tiny-pipe> <out.json>
"""
import json, os, sys

import torch
from diffusers import (AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, FlowMatchEulerDiscreteScheduler,
                       LTX2Pipeline, LTX2VideoTransformer3DModel)
from diffusers.pipelines.ltx2 import LTX2TextConnectors
from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE
from transformers import Gemma3ForConditionalGeneration

DISTILLED = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875]
NO_GUIDANCE = dict(guidance_scale=1.0, stg_scale=0.0, modality_scale=1.0, guidance_rescale=0.0, audio_guidance_scale=1.0,
                   audio_stg_scale=0.0, audio_modality_scale=1.0, audio_guidance_rescale=0.0)

src, out_json = sys.argv[1:3]
j = lambda *p: os.path.join(src, *p)
te = Gemma3ForConditionalGeneration.from_pretrained(j("text_encoder")).eval()
pipe = LTX2Pipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(j("scheduler")),
                    vae=AutoencoderKLLTX2Video.from_pretrained(j("vae")).eval(),
                    audio_vae=AutoencoderKLLTX2Audio.from_pretrained(j("audio_vae"), low_cpu_mem_usage=False).eval(), text_encoder=te,
                    tokenizer=None, connectors=LTX2TextConnectors.from_pretrained(j("connectors")).eval(),
                    transformer=LTX2VideoTransformer3DModel.from_pretrained(j("transformer")).eval(),
                    vocoder=LTX2VocoderWithBWE.from_pretrained(j("vocoder")).eval())
sch = pipe.scheduler.config
assert not sch.use_dynamic_shifting and sch.shift == 1.0 and not sch.shift_terminal, dict(sch)

ids = [2, 117, 35, 240, 88, 61, 7, 199]  # ref_ltx2_23.py's prompt
L = 16
x = torch.zeros(1, L, dtype=torch.long)
m = torch.zeros(1, L, dtype=torch.long)
x[0, L - len(ids):] = torch.tensor(ids)
m[0, L - len(ids):] = 1
with torch.no_grad():
    pe = torch.stack(te(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states, dim=-1).flatten(2, 3)

W, H, NF, FPS = 64, 32, 9, 24.0
lf, lh, lw = (NF - 1) // 4 + 1, H // 8, W // 8
alen = round(NF / FPS * 16000 / 160 / 4)
gen = torch.Generator().manual_seed(7)  # the pipeline's draws, in its order
noise = torch.randn((1, 8, lf, lh, lw), generator=gen)
anoise = torch.randn((1, 4, alen, 4), generator=gen)

# Every scheduler step: the video's, then the audio scheduler's (a deep copy).
outs, orig = [], FlowMatchEulerDiscreteScheduler.step


def step(self, *a, **k):
    r = orig(self, *a, **k)
    outs.append(r[0].detach().clone())
    return r


FlowMatchEulerDiscreteScheduler.step = step
with torch.no_grad():
    lat, alat = pipe(prompt_embeds=pe, prompt_attention_mask=m, height=H, width=W, num_frames=NF, frame_rate=FPS,
                     num_inference_steps=len(DISTILLED), sigmas=DISTILLED, generator=torch.Generator().manual_seed(7),
                     max_sequence_length=L, output_type="latent", return_dict=False, **NO_GUIDANCE)
FlowMatchEulerDiscreteScheduler.step = orig
assert len(outs) == 2 * len(DISTILLED), len(outs)
print("latents", tuple(lat.shape), "audio", tuple(alat.shape), "sigmas", pipe.scheduler.sigmas.tolist(),
      "timesteps", pipe.scheduler.timesteps.tolist())
f = lambda t: [round(v, 7) for v in t.flatten().tolist()]
json.dump({"ids": ids, "L": L, "frames": NF, "height": H, "width": W, "fps": FPS, "audio_frames": alen,
           "sigmas": pipe.scheduler.sigmas.tolist(), "timesteps": pipe.scheduler.timesteps.tolist(),
           "noise": f(noise), "audio_noise": f(anoise), "steps": [f(t) for t in outs[0::2]],
           "audio_steps": [f(t) for t in outs[1::2]], "latents": {"shape": list(lat.shape), "data": f(lat)},
           "audio_latents": {"shape": list(alat.shape), "data": f(alat)}}, open(out_json, "w"))

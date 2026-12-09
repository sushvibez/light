#!/usr/bin/env python3
"""Tiny LTX-2 two-stage reference (diffusers 0.42.1, CPU, F32) for
diffusion/ltx2_upsample_test.go, on the tiny pipeline that
ref_ltx2_pipe.py writes (diffusion/testdata/ltx2-tiny-pipe):

* a tiny LTX2LatentUpsamplerModel (8 latent channels, 32 mid channels, one
  ResBlock per stage, dims 3, rational scale 2.0) saved as the pipeline's
  latent_upsampler/, and a scale-1.5 one (pixel shuffle 3 + binomial blur
  at stride 2) in ltx2-tiny-upsampler-x1.5/: one forward each, plus
  LTX2LatentUpsamplePipeline's AdaIN (factor 0.7) and tone mapping (0.4);
* the two-stage recipe of diffusers' LTX-2 docs: LTX2Pipeline at 32 x 32
  (half of 64 x 64), 5 frames, 3 steps, CFG 3 / 7, modality 3, rescale
  0.7, output_type="latent"; LTX2LatentUpsamplePipeline(latents=...,
  output_type="latent"); LTX2Pipeline(latents=upsampled,
  audio_latents=stage-1 audio, sigmas=STAGE_2_DISTILLED_SIGMA_VALUES,
  noise_scale=its first value) with the scheduler's dynamic shifting and
  terminal stretch off, once with stage 1's guidance and once with none;
* the same through LTX2ImageToVideoPipeline (first frame held in both
  stages).

The stage-2 noise (_create_noised_state's randn) is recorded: the video's
as (1, C, F, H, W), the audio's unpacked to (1, C, L, M).

    python scripts/verify/ref_ltx2_upsample.py <tiny pipe dir> <out.json> [<temporal out dir>]
"""
import json, os, shutil, sys

import numpy as np
import torch
from PIL import Image
from diffusers import (FlowMatchEulerDiscreteScheduler, LTX2ImageToVideoPipeline, LTX2LatentUpsamplePipeline,
                       LTX2Pipeline)
from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
from diffusers.pipelines.ltx2.utils import STAGE_2_DISTILLED_SIGMA_VALUES
from diffusers.utils.torch_utils import randn_tensor

pipe_dir, out_json = sys.argv[1], sys.argv[2]
torch.manual_seed(0)


def upsampler(scale):
    m = LTX2LatentUpsamplerModel(in_channels=8, mid_channels=32, num_blocks_per_stage=1, dims=3,
                                 spatial_upsample=True, temporal_upsample=False, rational_spatial_scale=scale).eval()
    with torch.no_grad():  # visible GroupNorm affines
        for n, p in m.named_parameters():
            if "norm" in n:
                p.normal_(0.5 if n.endswith("weight") else 0.0, 0.3)
    return m


up2, up15 = upsampler(2.0), upsampler(1.5)
up_dir = os.path.join(pipe_dir, "latent_upsampler")
x15_dir = os.path.join(os.path.dirname(pipe_dir), "ltx2-tiny-upsampler-x1.5")
for m, d in ((up2, up_dir), (up15, x15_dir)):
    if os.path.exists(d):
        shutil.rmtree(d)
    m.save_pretrained(d, safe_serialization=True)

# The fixture keeps the audio VAE's decoder only: its encoder is initialised, not left on the meta device.
from diffusers import AutoencoderKLLTX2Audio
avae = AutoencoderKLLTX2Audio.from_pretrained(os.path.join(pipe_dir, "audio_vae"), low_cpu_mem_usage=False)
pipe = LTX2Pipeline.from_pretrained(pipe_dir, audio_vae=avae, tokenizer=None, duration_head=None, processor=None,
                                    prompt_enhancer=None)
te, vae = pipe.text_encoder, pipe.vae
L = 16
ids = [2, 117, 35, 240, 88, 61, 7, 199]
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

# The upsampler modules alone.
g = torch.Generator().manual_seed(5)
ux = torch.randn((1, 8, 3, 4, 6), generator=g) * 1.5
with torch.no_grad():
    uy2, uy15 = up2(ux), up15(ux)
ups = LTX2LatentUpsamplePipeline(vae=vae, latent_upsampler=up2)
with torch.no_grad():
    uadain = ups(latents=ux, output_type="latent", adain_factor=0.7, tone_map_compression_ratio=0.4,
                 return_dict=False)[0]

W, H, NF, FPS, STEPS = 64, 64, 5, 24.0, 3
lf = (NF - 1) // 4 + 1
alen = round(NF / FPS * 16000 / 160 / 4)
gen = torch.Generator().manual_seed(42)
noise = torch.randn((1, 8, lf, H // 16, W // 16), generator=gen)
anoise = torch.randn((1, 4, alen, 4), generator=gen)
guide = dict(guidance_scale=3.0, stg_scale=0.0, audio_stg_scale=0.0, modality_scale=3.0, audio_guidance_scale=7.0,
             guidance_rescale=0.7)
none = dict(guidance_scale=1.0, stg_scale=0.0, audio_stg_scale=0.0, modality_scale=1.0, audio_guidance_scale=1.0,
            audio_modality_scale=1.0, guidance_rescale=0.0, audio_guidance_rescale=0.0)
kw = dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
          num_frames=NF, frame_rate=FPS, max_sequence_length=L, return_dict=False)
sch1 = pipe.scheduler
sch2 = FlowMatchEulerDiscreteScheduler.from_config(sch1.config, use_dynamic_shifting=False, shift_terminal=None)

recorded = []


def noised(latents, noise_scale, generator=None):
    n = randn_tensor(latents.shape, generator=generator, device=latents.device, dtype=latents.dtype)
    recorded.append(n.clone())
    return noise_scale * n + (1 - noise_scale) * latents


LTX2Pipeline._create_noised_state = staticmethod(noised)
LTX2ImageToVideoPipeline._create_noised_state = staticmethod(noised)


def two_stage(p, extra, stage2):
    p.scheduler = sch1
    with torch.no_grad():
        lat, alat = p(height=H // 2, width=W // 2, num_inference_steps=STEPS, output_type="latent",
                      generator=torch.Generator().manual_seed(42), **guide, **kw, **extra)
        upl = LTX2LatentUpsamplePipeline(vae=vae, latent_upsampler=up2)(latents=lat, output_type="latent",
                                                                          return_dict=False)[0]
    out = {"stage1": lat, "stage1_audio": alat, "upsampled": upl}
    for name, g2 in stage2:
        p.scheduler = sch2
        recorded.clear()
        with torch.no_grad():
            r = dict(latents=upl, audio_latents=alat, num_inference_steps=len(STAGE_2_DISTILLED_SIGMA_VALUES),
                     sigmas=STAGE_2_DISTILLED_SIGMA_VALUES, noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0],
                     **g2, **kw, **extra)
            vlat, valat = p(output_type="latent", generator=torch.Generator().manual_seed(7), **r)
            recorded.clear()
            vid, wav = p(output_type="pt", generator=torch.Generator().manual_seed(7), **r)
        vn, an = recorded[0], recorded[1]
        if vn.ndim == 3:  # LTX2Pipeline noises the packed (1, F·H·W, C) tokens
            _, c, nf, nh, nw = upl.shape
            vn = vn.reshape(1, nf, nh, nw, c).permute(0, 4, 1, 2, 3).contiguous()
        an = an.unflatten(2, (4, -1)).transpose(1, 2)  # packed (1, L, C·M) -> (1, C, L, M)
        out[name] = {"noise": vn, "audio_noise": an, "latents": vlat, "audio_latents": valat,
                     "video": vid.permute(0, 2, 1, 3, 4).contiguous(), "wav": wav}
    return out


t2v = two_stage(pipe, {}, [("guided", guide), ("plain", none)])
img_path = os.path.join(os.path.dirname(out_json), "ltx2-tiny-image.png")
i2v = LTX2ImageToVideoPipeline(**pipe.components)
i2 = two_stage(i2v, dict(image=Image.open(img_path), image_crf=0), [("plain", none)])

f = lambda t: [round(v, 7) for v in t.flatten().tolist()]


def dump(o):
    if isinstance(o, dict):
        return {k: dump(v) for k, v in o.items()}
    return {"shape": list(o.shape), "data": f(o)}


json.dump({"ids": ids, "neg": neg, "L": L, "steps": STEPS, "frames": NF, "height": H, "width": W, "fps": FPS,
           "audio_frames": alen, "noise": f(noise), "audio_noise": f(anoise), "up_in": dump(ux),
           "up2": dump(uy2), "up15": dump(uy15), "up_adain": dump(uadain), "t2v": dump(t2v), "i2v": dump(i2)},
          open(out_json, "w"))
print("stage 1", tuple(t2v["stage1"].shape), "upsampled", tuple(t2v["upsampled"].shape), "stage 2",
      tuple(t2v["guided"]["latents"].shape), tuple(t2v["guided"]["video"].shape))

# The temporal upsampler (optional third argument: its output folder,
# diffusion/testdata/ltx2-upsample-tiny): a tiny LTX2LatentUpsamplerModel
# with temporal_upsample (3D conv to 2x channels shuffled into frames, the
# first dropped: F -> 2F - 1), one forward, and the temporal two-stage
# recipe: LTX2Pipeline at 64 x 32, 5 frames, 12 fps (guided as above),
# the temporal upsampler, then LTX2Pipeline(latents=upsampled,
# audio_latents=stage-1 audio, frame_rate=24, sigmas=STAGE_2, noise_scale)
# unguided: 9 frames at 24 fps.
if len(sys.argv) > 3:
    tdir = sys.argv[3]
    torch.manual_seed(11)
    tup = LTX2LatentUpsamplerModel(in_channels=8, mid_channels=32, num_blocks_per_stage=1, dims=3,
                                   spatial_upsample=False, temporal_upsample=True).eval()
    with torch.no_grad():
        for n, p_ in tup.named_parameters():
            if "norm" in n:
                p_.normal_(0.5 if n.endswith("weight") else 0.0, 0.3)
    up_t = os.path.join(tdir, "temporal_upsampler")
    if os.path.exists(up_t):
        shutil.rmtree(up_t)
    tup.save_pretrained(up_t, safe_serialization=True)
    with torch.no_grad():
        uyt = tup(ux)
    TW, TH, TF, TFPS = 64, 32, 9, 24.0
    f1 = (TF - 1) // 2 + 1
    tl1 = (f1 - 1) // 4 + 1
    ta1 = round(f1 / (TFPS / 2) * 16000 / 160 / 4)
    g = torch.Generator().manual_seed(21)
    tnoise = torch.randn((1, 8, tl1, TH // 8, TW // 8), generator=g)
    tanoise = torch.randn((1, 4, ta1, 4), generator=g)
    tkw = dict(kw, num_frames=f1, frame_rate=TFPS / 2)
    pipe.scheduler = sch1
    with torch.no_grad():
        # Drawn by the pipeline from the same seed (tnoise / tanoise are those draws): latents=tnoise would be
        # normalised with the VAE's latent mean / std first, not used as the starting noise.
        tlat, talat = pipe(height=TH, width=TW, num_inference_steps=STEPS, output_type="latent",
                           generator=torch.Generator().manual_seed(21), **guide, **tkw)
        tupl = LTX2LatentUpsamplePipeline(vae=vae, latent_upsampler=tup)(latents=tlat, output_type="latent",
                                                                          return_dict=False)[0]
    pipe.scheduler = sch2
    r = dict(kw, num_frames=TF, frame_rate=TFPS, latents=tupl, audio_latents=talat,
             num_inference_steps=len(STAGE_2_DISTILLED_SIGMA_VALUES), sigmas=STAGE_2_DISTILLED_SIGMA_VALUES,
             noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0], **none)
    recorded.clear()
    with torch.no_grad():
        vlat, valat = pipe(output_type="latent", generator=torch.Generator().manual_seed(7), **r)
        recorded.clear()
        vid, wav = pipe(output_type="pt", generator=torch.Generator().manual_seed(7), **r)
    vn, an = recorded[0], recorded[1]
    _, c, nf, nh, nw = tupl.shape
    vn = vn.reshape(1, nf, nh, nw, c).permute(0, 4, 1, 2, 3).contiguous()
    an = an.unflatten(2, (4, -1)).transpose(1, 2)
    json.dump({"width": TW, "height": TH, "frames": TF, "fps": TFPS, "noise": dump(tnoise),
               "audio_noise": dump(tanoise), "up_out": dump(uyt), "stage1": dump(tlat), "stage1_audio": dump(talat),
               "upsampled": dump(tupl), "plain": dump({"noise": vn, "audio_noise": an, "latents": vlat,
                                                        "audio_latents": valat,
                                                        "video": vid.permute(0, 2, 1, 3, 4).contiguous(),
                                                        "wav": wav})},
              open(os.path.join(tdir, "temporal.json"), "w"))
    print("temporal: stage 1", tuple(tlat.shape), "upsampled", tuple(tupl.shape), "stage 2", tuple(vlat.shape),
          tuple(vid.shape), "audio", tuple(talat.shape))

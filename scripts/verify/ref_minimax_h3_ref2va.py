#!/usr/bin/env python3
"""Tiny MiniMax-H3 ref2va reference (diffusers 0.42.1, CPU, F32) for
diffusion/minimax_h3_test.go, on the tiny pipeline ref_minimax_h3.py writes
(diffusion/testdata/minimax-h3-tiny-pipe; its transformer doubles as
transformer_ref, the two checkpoints sharing one architecture).

    python -I scripts/verify/ref_minimax_h3_ref2va.py <pipe_dir> <ref.safetensors>

References, in packed order: an image (diffusion/testdata/minimax-h3-ref-image.png,
40 x 24, normalized with MiniMaxH3Ref2VASetupStep's image rule at a
reference_image_short_edge of 32 -> 64 x 32, Pillow Lanczos) and an audio
clip (2 x 3000 samples at 32 kHz, truncated to the generated duration). The
loop is diffusers' own pieces: _build_presentation (labels "<Picture 1>: ",
"<Audio 1>: "), get_qwen3vl_prompt_embeds, encode_vae_condition, the audio
VAE's posterior mean (channel-major normalized rows),
build_ref2va_packed_sequence, scale_noise at 0.999 for the image rows,
build_row_timesteps with the audio reference rows at 1.0, the two
MiniMaxH3Schedulers stepping only the generated rows. Noise is drawn here
and saved.
"""
import os, sys

import numpy as np
import torch
from PIL import Image
from diffusers import (AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Scheduler,
                       MiniMaxH3Transformer3DModel)
from diffusers.modular_pipelines.minimax_h3.before_denoise import (MiniMaxH3Ref2VAPrepareLayoutStep,
                                                                   MiniMaxH3SetTimestepsStep, patchify_video_latents)
from diffusers.modular_pipelines.minimax_h3.encoders import (MiniMaxH3Ref2VATextEncoderStep, encode_vae_condition,
                                                             get_qwen3vl_prompt_embeds)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (align_num_frames, audio_latent_num_frames,
                                                                     video_latent_num_frames)
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3AudioReference, MiniMaxH3ImageReference
from diffusers.image_processor import VaeImageProcessor
from safetensors.torch import save_file
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

pipe_dir, out_ref = sys.argv[1], sys.argv[2]
REPO = "MiniMaxAI/MiniMax-H3"
TEXT_LAYER = 2
tr = MiniMaxH3Transformer3DModel.from_pretrained(os.path.join(pipe_dir, "transformer")).eval()
vae = AutoencoderKLMiniMaxH3.from_pretrained(os.path.join(pipe_dir, "vae")).eval()
avae = AutoencoderKLMiniMaxH3Audio.from_pretrained(os.path.join(pipe_dir, "audio_vae")).eval()
te = Qwen3VLForConditionalGeneration.from_pretrained(os.path.join(pipe_dir, "text_encoder"),
                                                     torch_dtype=torch.float32).eval()
tok = AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer")
proc = AutoProcessor.from_pretrained(REPO, subfolder="processor")
sched = MiniMaxH3Scheduler(shift=12.0)
asched = MiniMaxH3Scheduler(shift=3.0)
refs = {}


def put(name, t):
    refs[name] = t.detach().to(torch.float32).contiguous().clone()


H, W, FRAMES, STEPS, SHORT = 32, 64, 22, 4, 32
prompt = "The fox from the picture sings along to the melody, snow falling."
frames = align_num_frames(FRAMES, 17, 5)
nlat = video_latent_num_frames(frames, 17, 5)
naud = audio_latent_num_frames(frames)
lh, lw = H // 16, W // 16
pixel_mean, pixel_std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
vmean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
vstd = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
amean = torch.tensor(avae.config.latents_mean).view(1, -1, 1)
astd = torch.tensor(avae.config.latents_std).view(1, -1, 1)

# The references.
img_path = os.path.join(os.path.dirname(out_ref), "minimax-h3-ref-image.png")
rs = np.random.RandomState(11)
Image.fromarray((rs.rand(24, 40, 3) * 255).astype(np.uint8)).save(img_path)
image = Image.open(img_path).convert("RGB")
w0, h0 = image.size
scale = SHORT / min(w0, h0)
th, tw = max(32, round(h0 * scale / 32) * 32), max(32, round(w0 * scale / 32) * 32)
image = VaeImageProcessor(vae_scale_factor=16).resize(image, height=th, width=tw)
g = torch.Generator().manual_seed(500)
wave = 0.3 * torch.randn(2, 3000, generator=g)
wave_used = wave[:, : int(frames / 24 * 32000)]
references = [MiniMaxH3ImageReference(image=image), MiniMaxH3AudioReference(audio=wave_used, sample_rate=32000)]

# Presentation and conditioner.
merge = proc.image_processor.merge_size ** 2
v = proc.image_processor(images=[image], return_tensors="pt")
vision = {"pixel_values": v["pixel_values"], "image_grid_thw": v["image_grid_thw"]}
counts = [int(gr.prod()) // merge for gr in v["image_grid_thw"]]
token_ids, token_tags = MiniMaxH3Ref2VATextEncoderStep._build_presentation(tok, prompt, references, counts, [], [])
with torch.no_grad():
    emb = get_qwen3vl_prompt_embeds(te, proc, token_ids, vision, text_encoder_layer=TEXT_LAYER, device="cpu",
                                    dtype=torch.float32)

# Reference encoding.
px = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None, :, None]
with torch.no_grad():
    cond = encode_vae_condition(vae, px, pixel_mean, pixel_std, 42)
    post = vae.encode((px.float() / 255 - torch.tensor(pixel_mean).view(1, -1, 1, 1, 1))
                      / torch.tensor(pixel_std).view(1, -1, 1, 1, 1), return_dict=False)[0]
post_noise = torch.randn(post.mean.shape, generator=torch.Generator().manual_seed(42))
with torch.no_grad():
    am = avae.encode(wave_used[:, None], return_dict=False)[0].mode().float().transpose(1, 2)
arows = ((am - amean.view(1, 1, -1)) / astd.view(1, 1, -1)).reshape(-1, am.shape[-1])

pos, ttags, vidx, aidx, tidx, ncv, nca = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
    torch.tensor(token_tags), references, [cond], [arows], nlat, lh, lw, naud, (1, 2, 2), 2, 2, 0)
g = torch.Generator().manual_seed(400)
cond_noise = torch.randn(cond.shape, generator=g)
cond_rows = patchify_video_latents(sched.scale_noise(cond, 0.999, cond_noise), (1, 2, 2))
noise_v = torch.randn(1, 4, nlat, lh, lw, generator=g)
noise_a = torch.randn(naud * 2, 6, generator=g)
lat_v = torch.cat([cond_rows, patchify_video_latents(noise_v, (1, 2, 2))])
lat_a = torch.cat([arows, noise_a])
sched.set_timesteps(STEPS)
asched.set_timesteps(STEPS)
for i, (t, ta) in enumerate(zip(sched.timesteps, asched.timesteps)):
    ts, tsi = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, ncv, nca, tidx.numel(), float(t), float(ta),
                                                           max(float(t), 0.999), 1.0)
    with torch.no_grad():
        pv, pa = tr(hidden_states=lat_v[None], audio_hidden_states=lat_a[None], encoder_hidden_states=emb,
                    timestep=ts, timestep_indices=tsi, token_tags=ttags, position_ids=pos, video_indices=vidx,
                    audio_indices=aidx, text_indices=tidx, return_dict=False)
    lat_v[ncv:] = sched.step(pv[0, ncv:].float(), t, lat_v[ncv:], return_dict=False)[0]
    lat_a[nca:] = asched.step(pa[0, nca:].float(), ta, lat_a[nca:], return_dict=False)[0]
rows = lat_v[ncv:].reshape(1, nlat, lh // 2, lw // 2, 4, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
vlat = rows.reshape(1, 4, nlat, lh, lw)
alat = lat_a[nca:].reshape(2, naud, 6).permute(0, 2, 1)
with torch.no_grad():
    video = vae.decode(vlat * vstd + vmean, return_dict=False)[0]
    video = (video.float() * torch.tensor(pixel_std).view(1, -1, 1, 1, 1)
             + torch.tensor(pixel_mean).view(1, -1, 1, 1, 1)).clamp(0, 1)
    audio = avae.decode(alat * astd + amean, return_dict=False)[0].permute(1, 0, 2)

refs["ref2va_ids"] = torch.tensor(token_ids, dtype=torch.int64)
refs["ref2va_tags"] = torch.tensor(token_tags, dtype=torch.int64)
refs["ref2va_vidx"] = vidx.to(torch.int64).contiguous()
refs["ref2va_aidx"] = aidx.to(torch.int64).contiguous()
refs["ref2va_pos"] = pos.to(torch.float64).contiguous()
for k, t in dict(wave=wave, embeds=emb, cond_lat=cond, cond_noise=cond_noise, post_noise=post_noise,
                 audio_rows=arows, noise_v=noise_v, noise_a=noise_a, latents=vlat, audio_latents=alat,
                 video=video, audio=audio).items():
    put("ref2va_" + k, t)
save_file(refs, out_ref)
print("ref image", image.size, "tokens", len(token_ids), "S", pos.shape[0], "cond rows", ncv, "audio ref rows", nca,
      "video", tuple(video.shape), "audio", tuple(audio.shape))

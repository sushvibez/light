#!/usr/bin/env python3
"""Tiny MiniMax-H3 references (diffusers 0.42.1 + transformers, CPU, F32)
for models/minimax_h3_test.go and diffusion/minimax_h3_test.go.

    python -I scripts/verify/ref_minimax_h3.py <pipe_dir> <ref.safetensors>

Builds a seeded tiny MiniMax-H3 - a MiniMaxH3Transformer3DModel (hidden 24 <
heads x head_dim 32, as in the real 5376 < 7168), an AutoencoderKLMiniMaxH3
(causal CNN encoder, ViT decoder, the real 16x / 4x compression and 17-frame
clips), an AutoencoderKLMiniMaxH3Audio (DAC encoder, BigVGAN decoder, the real
800x hop) and a tiny Qwen3-VL conditioner - saved in the diffusers layout
(MiniMax-H3's tokenizer and processor config, schedulers with the real shifts),
and writes per-module references plus two pipeline runs (t2va, and fl2va with
a first keyframe) to <ref.safetensors>.

The pipeline loop is diffusers' own pieces - MiniMaxH3PrepareLayoutStep's
build_packed_sequence, MiniMaxH3SetTimestepsStep's build_row_timesteps,
patchify_video_latents, encode_vae_condition, the two MiniMaxH3Schedulers and
the decode steps' arithmetic - with the Qwen3-VL hidden state read at layer 2
(of 3; the real model reads 50 of 64) and all noise drawn here and saved.
"""
import json, os, shutil, sys

import numpy as np
import torch
from PIL import Image
from diffusers import (AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Scheduler,
                       MiniMaxH3Transformer3DModel)
from diffusers.modular_pipelines.minimax_h3.before_denoise import (MiniMaxH3PrepareLayoutStep,
                                                                   MiniMaxH3SetTimestepsStep, patchify_video_latents)
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition, get_qwen3vl_prompt_embeds
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (align_num_frames, audio_latent_num_frames,
                                                                     video_latent_num_frames)
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLConfig, Qwen3VLForConditionalGeneration

out_dir, out_ref = sys.argv[1], sys.argv[2]
REPO = "MiniMaxAI/MiniMax-H3"
TEXT_LAYER = 2
refs = {}


def put(name, t):
    refs[name] = t.detach().to(torch.float32).contiguous().clone()


def randomize(model, std, norm_center=1.0):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight") and p.ndim == 1:
                p.copy_(norm_center + 0.2 * torch.randn_like(p))
            else:
                p.normal_(0, std)


# 1. Components.
D_TXT = 16
torch.manual_seed(301)
tr = MiniMaxH3Transformer3DModel(num_attention_heads=2, attention_head_dim=16, hidden_size=24, num_layers=2,
                                 num_refiner_layers=1, ffn_dim=40, in_channels=4, audio_in_channels=6,
                                 patch_size=(1, 2, 2), text_dim=D_TXT, freq_dim=32, time_embed_hidden_dim=20,
                                 time_embed_dim=12, rope_freq_dim=2, rope_theta=10000.0).eval()
randomize(tr, 0.15)

torch.manual_seed(302)
vae = AutoencoderKLMiniMaxH3(latent_channels=4, block_out_channels=(8, 8, 16, 16, 16, 16), layers_per_block=1,
                             norm_num_groups=4, decoder_num_layers=2, decoder_num_attention_heads=2,
                             decoder_attention_head_dim=16, decoder_num_register_tokens=4, decoder_ffn_mult=2,
                             latents_mean=(0.1 * torch.randn(4)).tolist(),
                             latents_std=(1 + 0.2 * torch.rand(4)).tolist()).eval()
randomize(vae, 0.12)

torch.manual_seed(303)
avae = AutoencoderKLMiniMaxH3Audio(encoder_dim=4, latent_dim=24, latent_channels=6, num_attention_heads=2,
                                   decoder_dim=128, latents_mean=(0.1 * torch.randn(6)).tolist(),
                                   latents_std=(1 + 0.2 * torch.rand(6)).tolist()).eval()
with torch.no_grad():
    for name, p in avae.named_parameters():
        if name.endswith(".alpha") or name.endswith(".beta"):
            p.copy_(0.1 * torch.randn_like(p) + (1.0 if p.ndim == 3 else 0.0))  # Snake1d alpha ~1, SnakeBeta logs ~0
        elif name.endswith("weight_g"):
            p.copy_(0.5 + 0.2 * torch.rand_like(p))
        elif "norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        else:
            p.normal_(0, 0.1)

torch.manual_seed(304)
te = Qwen3VLForConditionalGeneration(Qwen3VLConfig(
    text_config=dict(vocab_size=151936, hidden_size=D_TXT, intermediate_size=32, num_hidden_layers=3,
                     num_attention_heads=2, num_key_value_heads=1, head_dim=8, rms_norm_eps=1e-6,
                     max_position_embeddings=4096, rope_theta=5000000.0,
                     rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1], "mrope_interleaved": True}),
    vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=D_TXT,
                       deepstack_visual_indexes=[0]),
    tie_word_embeddings=True)).eval()
with torch.no_grad():
    for name, p in te.named_parameters():
        p.copy_(1 + 0.2 * torch.randn_like(p)) if "norm" in name else p.normal_(0, 0.1)
        p.copy_(p.to(torch.bfloat16).float())  # stored at BF16 below

tok = AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer")
proc = AutoProcessor.from_pretrained(REPO, subfolder="processor")
sched = MiniMaxH3Scheduler(shift=12.0)
asched = MiniMaxH3Scheduler(shift=3.0)

if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
tr.save_pretrained(os.path.join(out_dir, "transformer"))
vae.save_pretrained(os.path.join(out_dir, "vae"))
avae.save_pretrained(os.path.join(out_dir, "audio_vae"))
te.save_pretrained(os.path.join(out_dir, "text_encoder"))
for f in os.listdir(os.path.join(out_dir, "text_encoder")):
    if f.endswith(".safetensors"):
        f = os.path.join(out_dir, "text_encoder", f)
        save_file({k: v.to(torch.bfloat16) for k, v in load_file(f).items()}, f, metadata={"format": "pt"})
sched.save_pretrained(os.path.join(out_dir, "scheduler"))
asched.save_pretrained(os.path.join(out_dir, "audio_scheduler"))
json.dump({"_class_name": "MiniMaxH3ModularPipeline", "_diffusers_version": "0.42.1",
           "light_text_encoder_layer": TEXT_LAYER,
           "note": "tiny random MiniMax-H3 for light's tests (scripts/verify/ref_minimax_h3.py); the tokenizer, "
                   "processor and text_encoder preprocessor config are MiniMaxAI/MiniMax-H3's"},
          open(os.path.join(out_dir, "model_index.json"), "w"), indent=1)
proc.image_processor.save_pretrained(os.path.join(out_dir, "text_encoder"))

# 2. Transformer alone: a fl2va-shaped layout (2 keyframe-vision rows tagged video in the text, one first
# keyframe, 3 latent frames of 2 x 4 latents, 5 audio latents per channel), three distinct timesteps.
torch.manual_seed(310)
tags = torch.tensor([1, 1, 0, 0, 1, 1, 1], dtype=torch.long)
pos, ttags, vidx, aidx, tidx, ncv, nca = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
    tags, 3, 4, 8, 5, (1, 2, 2), 2, 2, 0, ("first",))
nv, na, nt = vidx.numel(), aidx.numel(), tidx.numel()
x_v = torch.randn(1, nv, 16)
x_a = torch.randn(1, na, 6)
x_t = torch.randn(1, nt, D_TXT)
ts, tsi = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, ncv, nca, nt, 0.3, 0.55, 0.999, 1.0)
with torch.no_grad():
    ov, oa = tr(hidden_states=x_v, audio_hidden_states=x_a, encoder_hidden_states=x_t, timestep=ts,
                timestep_indices=tsi, token_tags=ttags, position_ids=pos, video_indices=vidx, audio_indices=aidx,
                text_indices=tidx, return_dict=False)
for k, v in dict(dit_video=x_v, dit_audio=x_a, dit_text=x_t, dit_timesteps=ts, dit_out_video=ov,
                 dit_out_audio=oa).items():
    put(k, v)
for k, v in dict(dit_ts_idx=tsi, dit_tags=ttags, dit_vidx=vidx, dit_aidx=aidx, dit_tidx=tidx).items():
    refs[k] = v.to(torch.int64).contiguous().clone()
refs["dit_pos"] = pos.to(torch.float64).contiguous().clone()
print("dit", tuple(ov.shape), tuple(oa.shape), "S", pos.shape[0], "timesteps", ts.tolist())

# 3. Video VAE: decode 12 latent frames (39 pixel frames: two 17-frame clips, cross-faded) at 2 x 4 latents;
# decode a 20 x 20 latent frame stack (tiled: 2 x 2 tiles of 16 with 64-pixel overlaps) of 7 latent frames;
# encode one 32 x 64 frame (spatial path), and 22 frames (chunked, token_drop).
torch.manual_seed(320)
z = torch.randn(1, 4, 12, 2, 4)
with torch.no_grad():
    dec = vae.decode(z, return_dict=False)[0]
put("vae_dec_z", z)
put("vae_dec_out", dec)
z2 = torch.randn(1, 4, 7, 20, 20)
with torch.no_grad():
    dec2 = vae.decode(z2, return_dict=False)[0]
put("vae_tile_z", z2)
put("vae_tile_out", dec2[:, :, ::5, ::4, ::4])  # subsampled: the Go test takes the same strides
img = torch.rand(1, 3, 1, 32, 64) * 2 - 1
vid = torch.rand(1, 3, 22, 32, 64) * 2 - 1
with torch.no_grad():
    m1 = vae.encode(img, return_dict=False)[0]
    m2 = vae.encode(vid, return_dict=False)[0]
put("vae_enc_img", img)
put("vae_enc_img_mean", m1.mean)
put("vae_enc_img_logvar", m1.logvar)
put("vae_enc_vid", vid)
put("vae_enc_vid_mean", m2.mean)
print("vae dec", tuple(dec.shape), tuple(dec2.shape), "enc", tuple(m1.mean.shape), tuple(m2.mean.shape))

# 4. Audio VAE: decode two channels of 9 latents; encode 2 x 2000 samples (padded to 2400).
torch.manual_seed(330)
az = torch.randn(2, 6, 9)
with torch.no_grad():
    aw = avae.decode(az, return_dict=False)[0]
wav = 0.5 * torch.randn(2, 1, 2000)
with torch.no_grad():
    am = avae.encode(wav, return_dict=False)[0].mean
put("avae_dec_z", az)
put("avae_dec_out", aw)
put("avae_enc_in", wav)
put("avae_enc_mean", am)
print("audio", tuple(aw.shape), tuple(am.shape))

# 5. Pipelines: t2va and fl2va (one first keyframe) at 32 x 64, 22 frames, 4 sigma points (3 steps).
H, W, FRAMES, STEPS = 32, 64, 22, 4
prompt = "A red fox runs through snow at dawn, its breath steaming; wind and soft crunching footsteps."
frames = align_num_frames(FRAMES, 17, 5)
nlat = video_latent_num_frames(frames, 17, 5)
naud = audio_latent_num_frames(frames)
lh, lw = H // 16, W // 16
pixel_mean, pixel_std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
vmean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
vstd = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
amean = torch.tensor(avae.config.latents_mean).view(1, -1, 1)
astd = torch.tensor(avae.config.latents_std).view(1, -1, 1)
keyframe = Image.fromarray((np.random.RandomState(5).rand(H, W, 3) * 255).astype(np.uint8))
keyframe.save(os.path.join(os.path.dirname(out_ref), "minimax-h3-keyframe.png"))


def run(name, keyframes):
    token_ids, token_tags, vision = [], [], {}
    if keyframes:
        v = proc.image_processor(images=keyframes, return_tensors="pt")
        vision = {"pixel_values": v["pixel_values"], "image_grid_thw": v["image_grid_thw"]}
        merge = proc.image_processor.merge_size ** 2
        for i in range(len(keyframes)):
            n = int(v["image_grid_thw"][i].prod()) // merge
            label = tok(f"<Picture {i + 1}>: ", add_special_tokens=False)["input_ids"]
            vis = ([tok.convert_tokens_to_ids("<|vision_start|>")] + [tok.convert_tokens_to_ids("<|image_pad|>")] * n
                   + [tok.convert_tokens_to_ids("<|vision_end|>")])
            token_ids += label + vis
            token_tags += [1] * len(label) + [0] * len(vis)
    pid = tok(prompt, add_special_tokens=False)["input_ids"]
    token_ids += pid
    token_tags += [1] * len(pid)
    with torch.no_grad():
        emb = get_qwen3vl_prompt_embeds(te, proc, token_ids, vision, text_encoder_layer=TEXT_LAYER,
                                        device="cpu", dtype=torch.float32)
    anchors = ("first",) * len(keyframes)
    pos, ttags, vidx, aidx, tidx, ncv, nca = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.tensor(token_tags), nlat, lh, lw, naud, (1, 2, 2), 2, 2, 0, anchors)
    g = torch.Generator().manual_seed(400)
    cond_rows, cond_noise, cond_lat = [], [], []
    for kf in keyframes:
        px = torch.from_numpy(np.array(kf)).permute(2, 0, 1)[None, :, None]
        with torch.no_grad():
            lat = encode_vae_condition(vae, px, pixel_mean, pixel_std, 42)
        # the posterior noise encode_vae_condition drew (seed 42), for the Go side
        cond_lat.append(lat)
        n = torch.randn(lat.shape, generator=g)
        cond_noise.append(n)
        cond_rows.append(patchify_video_latents(sched.scale_noise(lat, 0.999, n), (1, 2, 2)))
    noise_v = torch.randn(1, 4, nlat, lh, lw, generator=g)
    noise_a = torch.randn(naud * 2, 6, generator=g)
    lat_v = torch.cat(cond_rows + [patchify_video_latents(noise_v, (1, 2, 2))])
    lat_a = noise_a.clone()
    sched.set_timesteps(STEPS)
    asched.set_timesteps(STEPS)
    for i, (t, ta) in enumerate(zip(sched.timesteps, asched.timesteps)):
        ts, tsi = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, ncv, nca, tidx.numel(), float(t),
                                                               float(ta), max(float(t), 0.999), 1.0)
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
    refs[name + "_ids"] = torch.tensor(token_ids, dtype=torch.int64)
    refs[name + "_tags"] = torch.tensor(token_tags, dtype=torch.int64)
    put(name + "_embeds", emb)
    put(name + "_noise_v", noise_v)
    put(name + "_noise_a", noise_a)
    if keyframes:
        put(name + "_cond_lat", cond_lat[0])
        put(name + "_cond_noise", cond_noise[0])
    put(name + "_sigmas", sched.sigmas)
    put(name + "_asigmas", asched.sigmas)
    put(name + "_latents", vlat)
    put(name + "_audio_latents", alat)
    put(name + "_video", video)
    put(name + "_audio", audio)
    print(name, "tokens", len(token_ids), "S", pos.shape[0], "video", tuple(video.shape), "audio",
          tuple(audio.shape), "sigmas", [round(s, 5) for s in sched.sigmas.tolist()])


run("t2va", [])
run("fl2va", [keyframe])
# encode_vae_condition samples its posterior with torch.Generator().manual_seed(42): save that draw.
with torch.no_grad():
    post = vae.encode((torch.from_numpy(np.array(keyframe)).permute(2, 0, 1)[None, :, None].float() / 255
                       - torch.tensor(pixel_mean).view(1, -1, 1, 1, 1)) / torch.tensor(pixel_std).view(1, -1, 1, 1, 1),
                      return_dict=False)[0]
put("fl2va_post_noise", torch.randn(post.mean.shape, generator=torch.Generator().manual_seed(42)))
save_file(refs, out_ref)
print("wrote", out_ref, len(refs), "tensors")

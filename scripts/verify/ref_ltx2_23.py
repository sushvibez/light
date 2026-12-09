#!/usr/bin/env python3
"""Tiny LTX-2.3 / LTX-2.5 reference (diffusers 0.42.1, CPU, F32) for
diffusion/ltx2_23_test.go.

LTX-2.3 (diffusers/LTX-2.3-Distilled-Diffusers' configs, shrunk):
* LTX2TextConnectors with per_modality_projections (per-token RMS norm of
  the stacked Gemma states, separate video / audio projections with bias,
  scaled by sqrt(hidden / caption_channels)) and gated attention;
* LTX2VideoTransformer3DModel with gated_attn / audio_gated_attn (per-head
  2·sigmoid gates), cross_attn_mod / audio_cross_attn_mod (9 modulation
  rows: a shift / scale / gate for the prompt cross-attention's queries,
  prompt_adaln for its keys and values), perturbed_attn (STG skips the
  self-attention to its values) and use_prompt_embeddings False (no
  caption projection);
* AutoencoderKLLTX2Video laid out as 2.3's decoder: a spatio-temporal, a
  temporal and a spatial upsampler, no upsample residuals, zero padding;
* LTX2VocoderWithBWE (snake-beta HiFi-GAN with anti-aliased activations at
  the input rate, a causal STFT log-mel of its output, a second generator
  for the bandwidth extension, plus a Hann-sinc resampled skip);
* the distilled scheduler config (no dynamic shift, no terminal stretch).
Text-to-video + audio at 64 x 32, 9 frames, 3 steps, CFG 3 (audio 7), STG 1
at block 1, modality guidance 3, rescale 0.7.

LTX-2.5 transformer options on their own (one forward): ff_bias /
audio_ff_bias False, use_prompt_adaln_single False (static prompt tables),
use_keyframes_abs_pos_embedding (stored, not applied without a keyframes
mask).

    python scripts/verify/ref_ltx2_23.py <ltx2-tiny-pipe> <out pipe dir> <out 2.5 transformer dir> <out.json>

The Gemma 3 text encoder is ltx2-tiny-pipe's.
"""
import json, math, os, shutil, sys

import numpy as np
import torch
from diffusers import (AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, FlowMatchEulerDiscreteScheduler,
                       LTX2Pipeline, LTX2VideoTransformer3DModel)
from diffusers.pipelines.ltx2 import LTX2TextConnectors
from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE
from safetensors.torch import load_file, save_file
from transformers import Gemma3ForConditionalGeneration

src_dir, pipe_dir, t25_dir, out_json = sys.argv[1:5]
torch.manual_seed(0)

te = Gemma3ForConditionalGeneration.from_pretrained(os.path.join(src_dir, "text_encoder")).eval()
G, NL = 16, 3
L = 16
conn = LTX2TextConnectors(caption_channels=G, text_proj_in_factor=NL + 1, video_connector_num_attention_heads=2,
                          video_connector_attention_head_dim=8, video_connector_num_layers=2,
                          video_connector_num_learnable_registers=4, video_gated_attn=True,
                          audio_connector_num_attention_heads=2, audio_connector_attention_head_dim=4,
                          audio_connector_num_layers=2, audio_connector_num_learnable_registers=4,
                          audio_gated_attn=True, connector_rope_base_seq_len=64, rope_type="split",
                          per_modality_projections=True, video_hidden_dim=16, audio_hidden_dim=8,
                          proj_bias=True).eval()
tkw = dict(in_channels=8, out_channels=8, num_attention_heads=2, attention_head_dim=8, cross_attention_dim=16,
           vae_scale_factors=(4, 8, 8), audio_in_channels=16, audio_out_channels=16, audio_num_attention_heads=2,
           audio_attention_head_dim=4, audio_cross_attention_dim=8, num_layers=2, caption_channels=G,
           rope_type="split", gated_attn=True, audio_gated_attn=True, cross_attn_mod=True, audio_cross_attn_mod=True,
           perturbed_attn=True, use_prompt_embeddings=False)
tr = LTX2VideoTransformer3DModel(**tkw).eval()
tr25 = LTX2VideoTransformer3DModel(**tkw, ff_bias=False, audio_ff_bias=False, use_prompt_adaln_single=False,
                                   use_keyframes_abs_pos_embedding=True).eval()
with torch.no_grad():  # visible modulation tables and gates
    for m in (tr, tr25):
        for n, p in m.named_parameters():
            if "scale_shift_table" in n:
                p.normal_(0, 0.5)
            elif "to_gate_logits" in n or "keyframes" in n:
                p.normal_(0, 0.5)
    for n, p in conn.named_parameters():
        if "to_gate_logits" in n:
            p.normal_(0, 0.5)
vae = AutoencoderKLLTX2Video(in_channels=3, out_channels=3, latent_channels=8, block_out_channels=(8, 16, 16),
                             down_block_types=("LTX2VideoDownBlock3D",) * 3, decoder_block_out_channels=(16, 16, 32),
                             layers_per_block=(1, 1, 1, 1), decoder_layers_per_block=(1, 1, 1, 1),
                             spatio_temporal_scaling=(True, True, True),
                             decoder_spatio_temporal_scaling=(True, True, True),
                             decoder_inject_noise=(False, False, False, False),
                             downsample_type=("spatial", "temporal", "spatiotemporal"),
                             upsample_type=("spatiotemporal", "temporal", "spatial"),
                             upsample_residual=(False, False, False), upsample_factor=(2, 1, 2), patch_size=2,
                             patch_size_t=1, encoder_causal=True, decoder_causal=False,
                             encoder_spatial_padding_mode="zeros", decoder_spatial_padding_mode="zeros",
                             spatial_compression_ratio=8, temporal_compression_ratio=4).eval()
with torch.no_grad():
    vae.latents_mean.copy_(torch.randn(8) * 0.3)
    vae.latents_std.copy_(torch.rand(8) + 0.5)
avae = AutoencoderKLLTX2Audio(base_channels=16, output_channels=2, ch_mult=(1, 2, 4), num_res_blocks=1,
                              in_channels=2, latent_channels=4, norm_type="pixel", causality_axis="height",
                              mel_bins=16, double_z=True).eval()
with torch.no_grad():
    avae.latents_mean.copy_(torch.randn(16) * 0.3)
    avae.latents_std.copy_(torch.rand(16) + 0.5)
# Stage 1 at 16 kHz: 20 samples per mel frame (= the STFT hop); BWE x3 to 48 kHz: 60 per BWE mel frame.
HOP, NFFT, NMEL = 20, 64, 8
voc = LTX2VocoderWithBWE(in_channels=32, hidden_channels=16, out_channels=2, upsample_kernel_sizes=[8, 9],
                         upsample_factors=[4, 5], resnet_kernel_sizes=[3, 5], resnet_dilations=[[1, 3], [1, 2]],
                         bwe_in_channels=2 * NMEL, bwe_hidden_channels=16, bwe_out_channels=2,
                         bwe_upsample_kernel_sizes=[7, 8, 9], bwe_upsample_factors=[3, 4, 5],
                         bwe_resnet_kernel_sizes=[3, 5], bwe_resnet_dilations=[[1, 3], [1, 2]], filter_length=NFFT,
                         hop_length=HOP, window_length=NFFT, num_mel_channels=NMEL, input_sampling_rate=16000,
                         output_sampling_rate=48000).eval()
with torch.no_grad():
    for n, p in voc.named_parameters():
        if n.endswith("alpha") or n.endswith("beta"):  # snake-beta log-scale parameters
            p.normal_(0, 0.3)
    # The STFT / mel buffers are checkpoint data: a Hann-windowed DFT and a positive mel bank.
    nf = NFFT // 2 + 1
    win = torch.hann_window(NFFT, periodic=True, dtype=torch.float64)
    k = torch.arange(nf, dtype=torch.float64)[:, None]
    t = torch.arange(NFFT, dtype=torch.float64)[None, :]
    ang = 2 * math.pi * k * t / NFFT
    fb = torch.cat([torch.cos(ang) * win, -torch.sin(ang) * win], 0).float()[:, None, :]
    voc.mel_stft.stft_fn.forward_basis.copy_(fb)
    voc.mel_stft.stft_fn.inverse_basis.copy_(fb)
    voc.mel_stft.mel_basis.copy_(torch.rand(NMEL, nf) * 0.2)
sch = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False,
                                      base_shift=0.95, max_shift=2.05, base_image_seq_len=1024,
                                      max_image_seq_len=4096, shift_terminal=None, time_shift_type="exponential")
pipe = LTX2Pipeline(scheduler=sch, vae=vae, audio_vae=avae, text_encoder=te, tokenizer=None, connectors=conn,
                    transformer=tr, vocoder=voc)
for d in (pipe_dir, t25_dir):
    if os.path.exists(d):
        shutil.rmtree(d)
pipe.save_pretrained(pipe_dir, safe_serialization=True)
tr25.save_pretrained(t25_dir, safe_serialization=True)
_ap = os.path.join(pipe_dir, "audio_vae", "diffusion_pytorch_model.safetensors")
save_file({k: v for k, v in load_file(_ap).items() if not k.startswith("encoder.")}, _ap)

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
W, H, NF, FPS, STEPS = 64, 32, 9, 24.0, 3
lf, lh, lw = (NF - 1) // 4 + 1, H // 8, W // 8
alen = round(NF / FPS * 16000 / 160 / 4)
gen = torch.Generator().manual_seed(42)
noise = torch.randn((1, 8, lf, lh, lw), generator=gen)
anoise = torch.randn((1, 4, alen, 4), generator=gen)

with torch.no_grad():
    cv, ca, cm = conn(torch.cat([ne, pe]), torch.cat([nm, pm]), padding_side="left")
    vtok = LTX2Pipeline._pack_latents(noise)
    atok = LTX2Pipeline._pack_audio_latents(anoise)
    vc = tr.rope.prepare_video_coords(1, lf, lh, lw, "cpu", fps=FPS)
    ac = tr.audio_rope.prepare_audio_coords(1, alen, "cpu")
    t1 = torch.tensor([800.0])
    fk = dict(hidden_states=vtok, audio_hidden_states=atok, encoder_hidden_states=cv[1:],
              audio_encoder_hidden_states=ca[1:], timestep=t1, sigma=t1, encoder_attention_mask=cm[1:],
              audio_encoder_attention_mask=cm[1:], num_frames=lf, height=lh, width=lw, fps=FPS,
              audio_num_frames=alen, video_coords=vc, audio_coords=ac, use_cross_timestep=True, return_dict=False)
    fv, fa = tr(**fk)
    fvi, fai = tr(**fk, isolate_modalities=True)
    fvs, fas = tr(**fk, spatio_temporal_guidance_blocks=[1])
    f5v, f5a = tr25(**fk)
    f5vs, f5as = tr25(**fk, spatio_temporal_guidance_blocks=[0])
    dec = vae.decode(noise, return_dict=False)[0]
    mel_in = torch.randn((1, 2, 13, 16), generator=torch.Generator().manual_seed(3))
    voc_out = voc(mel_in)

kw = dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
          height=H, width=W, num_frames=NF, frame_rate=FPS, num_inference_steps=STEPS, guidance_scale=3.0,
          stg_scale=1.0, audio_stg_scale=1.0, spatio_temporal_guidance_blocks=[1], modality_scale=3.0,
          audio_guidance_scale=7.0, audio_modality_scale=3.0, guidance_rescale=0.7, audio_guidance_rescale=0.7,
          max_sequence_length=L, return_dict=False)
with torch.no_grad():
    lat, alat = pipe(output_type="latent", generator=torch.Generator().manual_seed(42), **kw)
    vid, wav = pipe(output_type="pt", generator=torch.Generator().manual_seed(42), **kw)
vid = vid.permute(0, 2, 1, 3, 4).contiguous()
print("latents", tuple(lat.shape), "audio", tuple(alat.shape), "video", tuple(vid.shape), "wav", tuple(wav.shape),
      "voc", tuple(voc_out.shape), "sigmas", pipe.scheduler.sigmas.tolist())
f = lambda t: [round(v, 7) for v in t.flatten().tolist()]


def arr(t):
    return {"shape": list(t.shape), "data": f(t)}


json.dump({"ids": ids, "neg": neg, "L": L, "steps": STEPS, "frames": NF, "height": H, "width": W, "fps": FPS,
           "audio_frames": alen, "noise": f(noise), "audio_noise": f(anoise), "conn_video": arr(cv),
           "conn_audio": arr(ca), "fwd_video": arr(fv), "fwd_audio": arr(fa), "fwd_video_iso": arr(fvi),
           "fwd_audio_iso": arr(fai), "fwd_video_stg": arr(fvs), "fwd_audio_stg": arr(fas),
           "fwd25_video": arr(f5v), "fwd25_audio": arr(f5a), "fwd25_video_stg": arr(f5vs),
           "fwd25_audio_stg": arr(f5as), "vae_decode": arr(dec), "voc_in": arr(mel_in), "voc_out": arr(voc_out),
           "latents": arr(lat), "audio_latents": arr(alat), "video": arr(vid), "wav": arr(wav)},
          open(out_json, "w"))

#!/usr/bin/env python3
"""Tiny LTX2Pipeline reference (diffusers 0.42.1, transformers 5.21, CPU,
F32) for diffusion/ltx2_test.go: a tiny Gemma 3 text encoder
(Gemma3ForConditionalGeneration, 3 layers, a sliding layer with window 4),
tiny LTX2TextConnectors (learnable registers), a tiny two-block
LTX2VideoTransformer3DModel (video + audio streams, a2v / v2a
cross-attention), a tiny AutoencoderKLLTX2Video (spatial, temporal and
spatio-temporal downsamplers; 8x spatial, 4x temporal), a tiny
AutoencoderKLLTX2Audio and LTX2Vocoder, and LTX-2's FlowMatchEuler config
(exponential dynamic shift, shift_terminal 0.1). Text-to-video + audio at
64 x 32, 9 frames, 24 fps, 4 steps with the default guidance stack: CFG 3
(audio 7) and modality-isolation guidance 3 in x0 space, rescale 0.7; STG
off (LTX-2's blocks have no perturbed attention: diffusers' STG pass is a
plain conditional forward there).

    python scripts/verify/ref_ltx2_pipe.py <pipe_dir> <out.json>

Prompts are fixed token ids: the prompt embeddings are built as
_get_gemma_prompt_embeds builds them (left padding to max_sequence_length,
every hidden state stacked) and passed in. The initial noise is drawn as
the pipeline draws it from a seeded CPU generator (video, then audio) and
recorded; the run itself uses the same generator. Also recorded: the
stacked text states of the prompt's tokens, the connectors' outputs, one
transformer forward, a VAE decode, the denoised (denormalised) video and
audio latents, the video in [0, 1] and the waveform.
"""
import json, os, shutil, sys

import torch
from diffusers import (AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, FlowMatchEulerDiscreteScheduler,
                       LTX2Pipeline, LTX2VideoTransformer3DModel)
from diffusers.pipelines.ltx2 import LTX2TextConnectors, LTX2Vocoder
from transformers import Gemma3Config, Gemma3ForConditionalGeneration

pipe_dir, out_json = sys.argv[1], sys.argv[2]
torch.manual_seed(0)

G = 16  # Gemma hidden size = caption_channels
NL = 3  # Gemma layers (4 hidden states)
tcfg = dict(vocab_size=300, hidden_size=G, intermediate_size=32, num_hidden_layers=NL, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, query_pre_attn_scalar=8, rms_norm_eps=1e-6, rope_theta=1e6,
            rope_local_base_freq=1e4, rope_scaling={"rope_type": "linear", "factor": 8.0}, sliding_window=4,
            layer_types=["sliding_attention", "full_attention", "sliding_attention"], max_position_embeddings=256,
            hidden_activation="gelu_pytorch_tanh", attn_logit_softcapping=None, final_logit_softcapping=None,
            pad_token_id=0, bos_token_id=2, eos_token_id=1)
vcfg = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=28,
            patch_size=14, vision_use_head=False)
te = Gemma3ForConditionalGeneration(Gemma3Config(text_config=tcfg, vision_config=vcfg, mm_tokens_per_image=1,
                                                 boi_token_index=297, eoi_token_index=298,
                                                 image_token_index=299)).eval()
with torch.no_grad():  # visible norm gains (Gemma's are zero-initialised)
    for n, p in te.named_parameters():
        if "norm" in n:
            p.normal_(0, 0.3)

L = 16  # max_sequence_length (a multiple of the 4 registers)
conn = LTX2TextConnectors(caption_channels=G, text_proj_in_factor=NL + 1, video_connector_num_attention_heads=2,
                          video_connector_attention_head_dim=8, video_connector_num_layers=2,
                          video_connector_num_learnable_registers=4, audio_connector_num_attention_heads=2,
                          audio_connector_attention_head_dim=8, audio_connector_num_layers=2,
                          audio_connector_num_learnable_registers=4, connector_rope_base_seq_len=64,
                          rope_type="split").eval()
tr = LTX2VideoTransformer3DModel(in_channels=8, out_channels=8, num_attention_heads=2, attention_head_dim=8,
                                 cross_attention_dim=16, vae_scale_factors=(4, 8, 8), audio_in_channels=16,
                                 audio_out_channels=16, audio_num_attention_heads=2, audio_attention_head_dim=4,
                                 audio_cross_attention_dim=8, num_layers=2, caption_channels=G,
                                 rope_type="split").eval()
with torch.no_grad():  # visible modulation tables
    for n, p in tr.named_parameters():
        if "scale_shift_table" in n:
            p.normal_(0, 0.5)
vae = AutoencoderKLLTX2Video(in_channels=3, out_channels=3, latent_channels=8, block_out_channels=(8, 16, 16),
                             down_block_types=("LTX2VideoDownBlock3D",) * 3, decoder_block_out_channels=(16, 32),
                             layers_per_block=(1, 1, 1, 1), decoder_layers_per_block=(1, 1, 1),
                             spatio_temporal_scaling=(True, True, True), decoder_spatio_temporal_scaling=(True, True),
                             decoder_inject_noise=(False, False, False),
                             downsample_type=("spatial", "temporal", "spatiotemporal"),
                             upsample_type=("spatiotemporal", "spatiotemporal"), upsample_residual=(True, True),
                             upsample_factor=(2, 2), patch_size=2, patch_size_t=1, encoder_causal=True,
                             decoder_causal=False, encoder_spatial_padding_mode="zeros",
                             decoder_spatial_padding_mode="reflect", spatial_compression_ratio=8,
                             temporal_compression_ratio=4).eval()
with torch.no_grad():
    vae.latents_mean.copy_(torch.randn(8) * 0.3)
    vae.latents_std.copy_(torch.rand(8) + 0.5)
avae = AutoencoderKLLTX2Audio(base_channels=16, output_channels=2, ch_mult=(1, 2, 4), num_res_blocks=1,
                              in_channels=2, latent_channels=4, norm_type="pixel", causality_axis="height",
                              mel_bins=16, double_z=True).eval()
with torch.no_grad():
    avae.latents_mean.copy_(torch.randn(16) * 0.3)
    avae.latents_std.copy_(torch.rand(16) + 0.5)
voc = LTX2Vocoder(in_channels=32, hidden_channels=16, out_channels=2, upsample_kernel_sizes=[4, 4],
                  upsample_factors=[2, 2], resnet_kernel_sizes=[3, 5], resnet_dilations=[[1, 3], [1, 2]],
                  output_sampling_rate=24000).eval()
sch = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=True,
                                      base_shift=0.95, max_shift=2.05, base_image_seq_len=1024,
                                      max_image_seq_len=4096, shift_terminal=0.1, time_shift_type="exponential")
pipe = LTX2Pipeline(scheduler=sch, vae=vae, audio_vae=avae, text_encoder=te, tokenizer=None, connectors=conn,
                    transformer=tr, vocoder=voc)
if os.path.exists(pipe_dir):
    shutil.rmtree(pipe_dir)
pipe.save_pretrained(pipe_dir, safe_serialization=True)
# Light reads the audio VAE's decoder only: drop the encoder's weights (half the fixture).
from safetensors.torch import load_file, save_file
_ap = os.path.join(pipe_dir, "audio_vae", "diffusion_pytorch_model.safetensors")
save_file({k: v for k, v in load_file(_ap).items() if not k.startswith("encoder.")}, _ap)

ids = [2, 117, 35, 240, 88, 61, 7, 199]  # <bos> first, as the tokenizer adds it
neg = [2, 5, 77]


def embeds(tok):
    """_get_gemma_prompt_embeds for token ids: left padding to L."""
    x = torch.zeros(1, L, dtype=torch.long)
    m = torch.zeros(1, L, dtype=torch.long)
    x[0, L - len(tok):] = torch.tensor(tok)
    m[0, L - len(tok):] = 1
    with torch.no_grad():
        hs = te(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states
    h = torch.stack(hs, dim=-1).flatten(2, 3)
    return h, m


pe, pm = embeds(ids)
ne, nm = embeds(neg)
W, H, NF, FPS, STEPS = 64, 32, 9, 24.0, 4
lf, lh, lw = (NF - 1) // 4 + 1, H // 8, W // 8
alen = round(NF / FPS * 16000 / 160 / 4)
gen = torch.Generator().manual_seed(42)
noise = torch.randn((1, 8, lf, lh, lw), generator=gen)
anoise = torch.randn((1, 4, alen, 4), generator=gen)

with torch.no_grad():
    cv, ca, cm = conn(torch.cat([ne, pe]), torch.cat([nm, pm]), padding_side="left")
    # one transformer forward: the packed noise at t = 800, the conditional prompt
    vtok = LTX2Pipeline._pack_latents(noise)
    atok = LTX2Pipeline._pack_audio_latents(anoise)
    vc = tr.rope.prepare_video_coords(1, lf, lh, lw, "cpu", fps=FPS)
    ac = tr.audio_rope.prepare_audio_coords(1, alen, "cpu")
    t1 = torch.tensor([800.0])
    fv, fa = tr(hidden_states=vtok, audio_hidden_states=atok, encoder_hidden_states=cv[1:],
                audio_encoder_hidden_states=ca[1:], timestep=t1, sigma=t1, encoder_attention_mask=cm[1:],
                audio_encoder_attention_mask=cm[1:], num_frames=lf, height=lh, width=lw, fps=FPS,
                audio_num_frames=alen, video_coords=vc, audio_coords=ac, use_cross_timestep=True, return_dict=False)
    fvi, fai = tr(hidden_states=vtok, audio_hidden_states=atok, encoder_hidden_states=cv[1:],
                  audio_encoder_hidden_states=ca[1:], timestep=t1, sigma=t1, encoder_attention_mask=cm[1:],
                  audio_encoder_attention_mask=cm[1:], num_frames=lf, height=lh, width=lw, fps=FPS,
                  audio_num_frames=alen, video_coords=vc, audio_coords=ac, isolate_modalities=True,
                  use_cross_timestep=True, return_dict=False)
    dec = vae.decode(noise, return_dict=False)[0]

kw = dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
          height=H, width=W, num_frames=NF, frame_rate=FPS, num_inference_steps=STEPS, guidance_scale=3.0,
          stg_scale=0.0, audio_stg_scale=0.0, modality_scale=3.0, audio_guidance_scale=7.0, guidance_rescale=0.7,
          max_sequence_length=L, return_dict=False)
with torch.no_grad():
    lat, alat = pipe(output_type="latent", generator=torch.Generator().manual_seed(42), **kw)
    vid, wav = pipe(output_type="pt", generator=torch.Generator().manual_seed(42), **kw)
vid = vid.permute(0, 2, 1, 3, 4).contiguous()  # (1, 3, F, H, W)
# Image-to-video on the same components: a 96 x 40 image (resized to 64 x 32
# with Pillow's Lanczos), no H.264 re-compression (image_crf=0).
import numpy as np
from PIL import Image
from diffusers import LTX2ImageToVideoPipeline
img_path = os.path.join(os.path.dirname(out_json), "ltx2-tiny-image.png")
rs = np.random.RandomState(3)
img = Image.fromarray((np.clip(rs.rand(40, 96, 3) * 0.6 + np.linspace(0, 0.4, 96)[None, :, None], 0, 1) * 255).astype(np.uint8))
img.save(img_path)
i2v = LTX2ImageToVideoPipeline(**pipe.components)
with torch.no_grad():
    px = i2v.video_processor.preprocess(Image.open(img_path), height=H, width=W)
    ilat = vae.encode(px.unsqueeze(2)).latent_dist.mode()
    ilat = LTX2Pipeline._normalize_latents(ilat, vae.latents_mean, vae.latents_std)
    ikw = dict(kw, image=Image.open(img_path), image_crf=0)
    ilat_out, ialat_out = i2v(output_type="latent", generator=torch.Generator().manual_seed(42), **ikw)
    ivid, iwav = i2v(output_type="pt", generator=torch.Generator().manual_seed(42), **ikw)
ivid = ivid.permute(0, 2, 1, 3, 4).contiguous()
# The text states of the prompt's tokens alone (what Light computes): (n, G * (NL + 1)).
pstates = pe[0, L - len(ids):]
print("latents", tuple(lat.shape), "audio", tuple(alat.shape), "video", tuple(vid.shape), "wav", tuple(wav.shape),
      "sigmas", pipe.scheduler.sigmas.tolist())
f = lambda t: [round(v, 7) for v in t.flatten().tolist()]
json.dump({"ids": ids, "neg": neg, "L": L, "steps": STEPS, "frames": NF, "height": H, "width": W, "fps": FPS,
           "audio_frames": alen, "noise": f(noise), "audio_noise": f(anoise), "states": f(pstates),
           "states_shape": list(pstates.shape), "conn_video": f(cv), "conn_audio": f(ca),
           "fwd_video": f(fv), "fwd_audio": f(fa), "fwd_video_iso": f(fvi), "fwd_audio_iso": f(fai),
           "vae_decode": f(dec), "vae_decode_shape": list(dec.shape), "latents": f(lat), "audio_latents": f(alat),
           "audio_latents_shape": list(alat.shape), "video": f(vid), "video_shape": list(vid.shape),
           "wav": f(wav), "wav_shape": list(wav.shape), "image_latent": f(ilat), "i2v_latents": f(ilat_out),
           "i2v_audio_latents": f(ialat_out), "i2v_video": f(ivid), "i2v_wav": f(iwav)}, open(out_json, "w"))

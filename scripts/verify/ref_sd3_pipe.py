#!/usr/bin/env python3
"""Tiny StableDiffusion3Pipeline references (diffusers, CPU, F32) for
diffusion/sd3_test.go.

    python -I scripts/verify/ref_sd3_pipe.py <testdata_dir>

Builds <testdata_dir>/sd3-tiny-pipe from seeded tiny components: two
CLIPTextModelWithProjection encoders (CLIP-L / CLIP-G stand-ins, hidden 12
and 16, so the 28-wide CLIP states are zero-padded to T5's 32), the tiny T5
encoder and tokenizers of flux-tiny-pipe (tokenizer_2 pads with "!" as
SD3's CLIP-G tokenizer does), a 16-channel AutoencoderKL (32 GroupNorm
groups, scale 2) and FlowMatchEulerDiscreteScheduler(shift=3). Three
SD3Transformer2DModel variants:

  transformer      SD3.5 Large style: qk_norm rms_norm
  transformer_x    SD3.5 Medium style (MMDiT-X): dual attention in blocks 0, 1
  transformer_v3   SD3 Medium style: no qk norm

pos_embed_max_size 16 with a 24 x 32 image (6 x 8 patches) checks the
cropped position table. Each variant runs 3 steps with classifier-free
guidance 4.5 (negative prompt "") from explicit latents; the Large style
also runs once without guidance (guidance_scale 1, as Large Turbo) and once
with skip-layer guidance (scale 2.8, layers [1], as SD3.5 Medium's recipe).
Writes sd3-tiny-pipe.json.
"""
import json, os, shutil, sys
import torch
from diffusers import (AutoencoderKL, FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel,
                       StableDiffusion3Pipeline)
from transformers import CLIPTextConfig, CLIPTextModelWithProjection, CLIPTokenizer, T5EncoderModel, AutoTokenizer

td = sys.argv[1]
flux = os.path.join(td, "flux-tiny-pipe")
out = os.path.join(td, "sd3-tiny-pipe")
if os.path.exists(out):
    shutil.rmtree(out)


def jitter(m, s=0.05):
    with torch.no_grad():
        for p in m.parameters():
            p.add_(s * torch.randn_like(p))
    return m.eval()


torch.manual_seed(0)
clip = lambda hidden, proj: CLIPTextModelWithProjection(CLIPTextConfig(
    vocab_size=1000, hidden_size=hidden, intermediate_size=37, num_hidden_layers=3, num_attention_heads=2,
    max_position_embeddings=77, projection_dim=proj, hidden_act="gelu", layer_norm_eps=1e-5,
    bos_token_id=0, eos_token_id=2, pad_token_id=1)).eval()
te1 = clip(12, 12)
te2 = clip(16, 16)
te3 = T5EncoderModel.from_pretrained(os.path.join(flux, "text_encoder_2")).eval()
tok1 = CLIPTokenizer.from_pretrained(os.path.join(flux, "tokenizer"))
tok2 = CLIPTokenizer.from_pretrained(os.path.join(flux, "tokenizer"), pad_token="!")
tok3 = AutoTokenizer.from_pretrained(os.path.join(flux, "tokenizer_2"))
vae = jitter(AutoencoderKL(in_channels=3, out_channels=3, latent_channels=16, block_out_channels=(32, 32),
                           down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
                           layers_per_block=1, norm_num_groups=32, use_quant_conv=False, use_post_quant_conv=False,
                           scaling_factor=1.5305, shift_factor=0.0609))
sched = FlowMatchEulerDiscreteScheduler(shift=3.0)


def transformer(layers, qk_norm, dual=()):
    return jitter(SD3Transformer2DModel(
        sample_size=8, patch_size=2, in_channels=16, num_layers=layers, attention_head_dim=8, num_attention_heads=4,
        joint_attention_dim=32, caption_projection_dim=32, pooled_projection_dim=28, out_channels=16,
        pos_embed_max_size=16, qk_norm=qk_norm, dual_attention_layers=dual), 0.1)


variants = {"transformer": transformer(2, "rms_norm"), "transformer_x": transformer(3, "rms_norm", (0, 1)),
            "transformer_v3": transformer(2, None)}
pipe = StableDiffusion3Pipeline(transformer=variants["transformer"], scheduler=sched, vae=vae,
                                text_encoder=te1, tokenizer=tok1, text_encoder_2=te2, tokenizer_2=tok2,
                                text_encoder_3=te3, tokenizer_3=tok3)
pipe.save_pretrained(out, safe_serialization=True)
for name in ("transformer_x", "transformer_v3"):
    variants[name].save_pretrained(os.path.join(out, name), safe_serialization=True)

prompt, H, W, steps, max_len, g = "a red cube on a blue table", 24, 32, 3, 16, 4.5
torch.manual_seed(3)
latents = torch.randn(1, 16, H // 2, W // 2)
r = lambda a: [round(v, 7) for v in a.flatten().tolist()]
res = {"prompt": prompt, "height": H, "width": W, "steps": steps, "max_seq_len": max_len, "guidance": g,
       "latents": r(latents), "latents_shape": list(latents.shape),
       "clip_ids": tok1(prompt, padding="max_length", max_length=77, truncation=True).input_ids,
       "clip2_ids": tok2(prompt, padding="max_length", max_length=77, truncation=True).input_ids,
       "t5_ids": tok3(prompt, padding="max_length", max_length=max_len, truncation=True).input_ids}
with torch.no_grad():
    pe, npe, pooled, npooled = pipe.encode_prompt(prompt, prompt, prompt, negative_prompt="",
                                                  max_sequence_length=max_len)
    res.update(prompt_embeds=r(pe), prompt_embeds_shape=list(pe.shape), negative_prompt_embeds=r(npe),
               pooled=r(pooled), negative_pooled=r(npooled))
    for name, m in variants.items():
        pipe.transformer = m
        img = pipe(prompt, negative_prompt="", height=H, width=W, num_inference_steps=steps, guidance_scale=g,
                   max_sequence_length=max_len, latents=latents.clone(), output_type="pt").images
        res["image_" + name] = r(img)
        print(name, tuple(img.shape), img.mean().item())
    res["sigmas"] = pipe.scheduler.sigmas.tolist()
    pipe.transformer = variants["transformer"]
    img = pipe(prompt, height=H, width=W, num_inference_steps=2, guidance_scale=1.0, max_sequence_length=max_len,
               latents=latents.clone(), output_type="pt").images
    res["image_noguidance"] = r(img)
    res["sigmas_noguidance"] = pipe.scheduler.sigmas.tolist()
    pipe.transformer = variants["transformer_x"]
    img = pipe(prompt, negative_prompt="", height=H, width=W, num_inference_steps=4, guidance_scale=g,
               max_sequence_length=max_len, latents=latents.clone(), output_type="pt",
               skip_guidance_layers=[1], skip_layer_guidance_scale=2.8,
               skip_layer_guidance_start=0.01, skip_layer_guidance_stop=0.6).images
    res["image_slg"] = r(img)
    print("slg", img.mean().item())
res["image_shape"] = list(img.shape)
json.dump(res, open(os.path.join(td, "sd3-tiny-pipe.json"), "w"))

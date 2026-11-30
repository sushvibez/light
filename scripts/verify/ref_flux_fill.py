#!/usr/bin/env python3
"""FLUX.1 Fill (FluxFillPipeline) reference on a tiny pipeline (diffusers,
CPU, F32) for diffusion/flux_test.go (TestFluxFillTinyMatchesDiffusers).

    .venv/bin/python scripts/verify/ref_flux_fill.py <diffusion/testdata> <out.json>

Writes diffusion/testdata/flux-fill-tiny-pipe: a FluxFillPipeline folder
with a seeded tiny VAE (2 latent channels, 2x: so the mask is
pixel-shuffled 2 x 2 into 4 channels per latent pixel), a tiny
guidance-embedding transformer taking 8 (latents) + 8 (masked-image
latents) + 16 (mask) packed channels and returning 8, and the tiny-flux-pipe
scheduler; the text encoders / tokenizers are tiny-flux-pipe's (the Go test
points the components there). Runs it on flux2-ref.png (80 x 64) with a
rectangle mask (written here, off the 2-pixel latent grid) for 3 steps at
guidance 30, strength 1 and 0.6, with the VAE's mode latents and explicit
noise.
"""
import json, os, shutil, sys
import torch
from PIL import Image, ImageDraw
import diffusers.pipelines.flux.pipeline_flux_fill as m
from diffusers import (AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxFillPipeline, FluxTransformer2DModel)
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

td, out_json = sys.argv[1], sys.argv[2]
base = os.path.join(td, "flux-tiny-pipe")
out_dir = os.path.join(td, "flux-fill-tiny-pipe")
m.retrieve_latents = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
W, H, steps, max_len, prompt = 80, 64, 3, 16, "a red cube on a blue table"
mask = Image.new("L", (W, H), 0)
ImageDraw.Draw(mask).rectangle((17, 9, 58, 44), fill=255)
mask.save(os.path.join(td, "flux-fill-mask.png"))
init = Image.open(os.path.join(td, "flux2-ref.png")).convert("RGB")

torch.manual_seed(81)
vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=2, block_out_channels=(32, 32),
                    down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
                    layers_per_block=1, norm_num_groups=32, use_quant_conv=False, use_post_quant_conv=False,
                    scaling_factor=1.2, shift_factor=0.05).eval()
with torch.no_grad():
    for p in vae.parameters():
        p.add_(0.05 * torch.randn_like(p))
torch.manual_seed(82)
tr = FluxTransformer2DModel(patch_size=1, in_channels=8 + 8 + 16, out_channels=8, num_layers=1, num_single_layers=1,
                            attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
                            pooled_projection_dim=32, guidance_embeds=True, axes_dims_rope=(4, 4, 8)).eval()
with torch.no_grad():
    for n, p in tr.named_parameters():
        p.normal_(0, 0.08) if not n.endswith("norm.weight") else p.add_(0.2 * torch.randn_like(p))
sched = FlowMatchEulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
pipe = FluxFillPipeline(scheduler=sched, vae=vae, transformer=tr,
                        text_encoder=CLIPTextModel.from_pretrained(os.path.join(base, "text_encoder")),
                        tokenizer=CLIPTokenizer.from_pretrained(os.path.join(base, "tokenizer")),
                        text_encoder_2=T5EncoderModel.from_pretrained(os.path.join(base, "text_encoder_2")),
                        tokenizer_2=T5TokenizerFast.from_pretrained(os.path.join(base, "tokenizer_2")))
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
pipe.save_pretrained(out_dir, safe_serialization=True)
for sub in ("text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2"):
    shutil.rmtree(os.path.join(out_dir, sub))  # the Go test reads tiny-flux-pipe's

r = lambda a: [round(v, 7) for v in a.flatten().tolist()]
out = {"prompt": prompt, "width": W, "height": H, "steps": steps, "max_seq_len": max_len, "guidance": 30.0}
for name, strength, seed in (("full", 1.0, 83), ("s06", 0.6, 84)):
    torch.manual_seed(seed)
    noise = torch.randn(1, 2, H // 2, W // 2)
    m.randn_tensor = lambda shape, generator=None, device=None, dtype=None, n=noise: n.clone()
    with torch.no_grad():
        img = pipe(prompt=prompt, image=init, mask_image=mask, height=H, width=W, strength=strength,
                   num_inference_steps=steps, guidance_scale=30.0, max_sequence_length=max_len,
                   output_type="pt").images
    print(name, "strength", strength, tuple(img.shape), "mean", img.mean().item())
    out[name] = {"strength": strength, "noise": r(noise), "noise_shape": list(noise.shape), "image": r(img)}
with torch.no_grad():
    mk = pipe.mask_processor.preprocess(mask, height=H, width=W)
    px = pipe.image_processor.preprocess(init, height=H, width=W)
    mp, mil = pipe.prepare_mask_latents(mk, px * (1 - mk), 1, 2, 1, H, W, torch.float32, "cpu", None)
out["fill_cond"] = r(torch.cat((mil, mp), dim=-1))
json.dump(out, open(out_json, "w"))

#!/usr/bin/env python3
"""FLUX.1 ControlNet (FluxControlNetPipeline, InstantX-style
FluxControlNetModel) reference on a tiny pipeline (diffusers, CPU, F32) for
diffusion/flux_test.go (TestFluxControlNetTinyMatchesDiffusers).

    .venv/bin/python scripts/verify/ref_flux_controlnet.py <diffusion/testdata> <out.json>

Writes diffusion/testdata/flux-cn-tiny: transformer/ (3 double, 2 single
blocks, guidance embeddings, the tiny-flux-pipe sizes) and controlnet/
(FluxControlNetModel with 2 double, 1 single blocks: so the transformer's
blocks share residuals as diffusers' interval_control spreads them; its
zero projections randomised). The rest of the pipeline is tiny-flux-pipe's.
Runs it at 80 x 64 on a drawn control image
(flux-cn-control.png, written here) for 3 steps at guidance 3.5,
conditioning scale 0.7, with explicit latents and the VAE's mode latents
for the control image; also the residuals of the first step.
"""
import json, os, shutil, sys
import torch
from PIL import Image, ImageDraw
import diffusers.pipelines.flux.pipeline_flux_controlnet as m
from diffusers import FluxControlNetModel, FluxControlNetPipeline, FluxPipeline, FluxTransformer2DModel

td, out_json = sys.argv[1], sys.argv[2]
base = os.path.join(td, "flux-tiny-pipe")
out_dir = os.path.join(td, "flux-cn-tiny")
m.retrieve_latents = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
W, H, steps, max_len, prompt, g, cs = 80, 64, 3, 16, "a red cube on a blue table", 3.5, 0.7
ctl = Image.new("RGB", (W, H), (0, 0, 0))
d = ImageDraw.Draw(ctl)
d.rectangle((10, 8, 50, 40), outline=(255, 255, 255), width=2)
d.line((0, 63, 79, 5), fill=(255, 255, 255), width=2)
ctl.save(os.path.join(td, "flux-cn-control.png"))

pipe = FluxPipeline.from_pretrained(base, torch_dtype=torch.float32)
tc = dict(pipe.transformer.config)
torch.manual_seed(91)
tr = FluxTransformer2DModel(patch_size=1, in_channels=tc["in_channels"], num_layers=3, num_single_layers=2,
                            attention_head_dim=tc["attention_head_dim"], num_attention_heads=tc["num_attention_heads"],
                            joint_attention_dim=tc["joint_attention_dim"], pooled_projection_dim=tc["pooled_projection_dim"],
                            guidance_embeds=True, axes_dims_rope=tc["axes_dims_rope"]).eval()
with torch.no_grad():
    for n, p in tr.named_parameters():
        p.normal_(0, 0.08) if not n.endswith("norm.weight") else p.add_(0.2 * torch.randn_like(p))
cn = FluxControlNetModel.from_transformer(tr, num_layers=2, num_single_layers=1,
                                          attention_head_dim=tc["attention_head_dim"],
                                          num_attention_heads=tc["num_attention_heads"]).eval()
torch.manual_seed(92)
with torch.no_grad():
    for n, p in cn.named_parameters():
        if n.startswith("controlnet_"):
            p.normal_(0, 0.1)
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
tr.save_pretrained(os.path.join(out_dir, "transformer"), safe_serialization=True)
cn.save_pretrained(os.path.join(out_dir, "controlnet"), safe_serialization=True)

cp = FluxControlNetPipeline(scheduler=pipe.scheduler, vae=pipe.vae, text_encoder=pipe.text_encoder,
                            tokenizer=pipe.tokenizer, text_encoder_2=pipe.text_encoder_2, tokenizer_2=pipe.tokenizer_2,
                            transformer=tr, controlnet=cn)
torch.manual_seed(93)
lat = torch.randn(1, 1, H, W)  # tiny-flux-pipe's VAE: 1 latent channel, 1x
packed = lat.view(1, 1, H // 2, 2, W // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, (H // 2) * (W // 2), 4)
with torch.no_grad():
    img = cp(prompt=prompt, control_image=ctl, height=H, width=W, num_inference_steps=steps, guidance_scale=g,
             controlnet_conditioning_scale=cs, max_sequence_length=max_len, latents=packed, output_type="pt").images
    # First-step residuals, from the pipeline's own pieces.
    pe, pooled, tids = cp.encode_prompt(prompt, None, max_sequence_length=max_len)
    ci = cp.prepare_image(ctl, W, H, 1, 1, "cpu", torch.float32)
    z = (cp.vae.encode(ci).latent_dist.mode() - cp.vae.config.shift_factor) * cp.vae.config.scaling_factor
    zp = cp._pack_latents(z, 1, z.shape[1], z.shape[2], z.shape[3])
    ids = cp._prepare_latent_image_ids(1, H // 2, W // 2, "cpu", torch.float32)
    t0 = cp.scheduler.timesteps[0]
    ds, ss = cn(hidden_states=packed, controlnet_cond=zp, conditioning_scale=cs, timestep=(t0 / 1000).expand(1),
                guidance=torch.tensor([g]), pooled_projections=pooled, encoder_hidden_states=pe, txt_ids=tids,
                img_ids=ids, return_dict=False)
print("image", tuple(img.shape), "mean", img.mean().item(), "residuals", len(ds), len(ss))
r = lambda a: [round(v, 7) for v in a.flatten().tolist()]
json.dump({"prompt": prompt, "width": W, "height": H, "steps": steps, "max_seq_len": max_len, "guidance": g,
           "scale": cs, "latents": r(lat), "latents_shape": list(lat.shape), "image": r(img),
           "t0": float(t0), "double": [r(x) for x in ds], "single": [r(x) for x in ss]}, open(out_json, "w"))

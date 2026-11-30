#!/usr/bin/env python3
"""Tiny SD 1.5 / SDXL editing references (diffusers 0.42, CPU, F32) for
models/sd_edit_test.go.

    .venv/bin/python scripts/verify/ref_sd_edit.py <models/testdata> <diffusion/testdata/flux-tiny-pipe> <out.json>

Builds two seeded tiny pipelines with 32-group norms (Light's GroupNorm
layout) and writes them as diffusers folders:

  sd-tiny-pipe:   CLIP-text (the tiny-flux-pipe one) + UNet2DConditionModel
                  (32 / 64, cross-attention at the first level, as SD 1.5)
                  + AutoencoderKL (32 / 32: 2x) + DDIM (SD 1.5's config);
                  unet_inpaint/ (9 input channels) and controlnet/
                  (ControlNetModel.from_unet, its zero convolutions
                  randomised) beside it.
  sdxl-tiny-pipe: two CLIP-text encoders (the second with a projection,
                  tokenizer_2 padding with "!"), an SDXL-style UNet (32 / 32)
                  (DownBlock2D then cross-attention at depth 2, linear
                  projections, text_time addition embedding with 8-wide time
                  ids), the same VAE layout; unet_inpaint/, controlnet/.

Then runs, at 48 x 32 for 4 DDIM steps with explicit noise and the VAE's
mode latents (retrieve_latents patched): text-to-image, image-to-image,
inpainting with the inpainting UNet (strength 1 and the SDXL default
0.9999 / 0.75) and with the plain UNet (known region pasted back), and
ControlNet (scale 0.8) — the SD*Pipeline classes themselves. Also records
the inpainting mask / masked-image latents and the ControlNet residuals of
the first step.
"""
import json, os, shutil, sys
import numpy as np
import torch
from PIL import Image, ImageDraw
import diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img as m_i2i
import diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_inpaint as m_inp
import diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_img2img as m_xi2i
import diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_inpaint as m_xinp
from diffusers import (AutoencoderKL, ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline,
                       StableDiffusionImg2ImgPipeline, StableDiffusionInpaintPipeline, StableDiffusionPipeline,
                       StableDiffusionXLControlNetPipeline, StableDiffusionXLImg2ImgPipeline,
                       StableDiffusionXLInpaintPipeline, StableDiffusionXLPipeline, UNet2DConditionModel)
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

td, flux_tiny, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
mode = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
for mod in (m_i2i, m_inp, m_xi2i, m_xinp):
    mod.retrieve_latents = mode

W, H, steps, f = 48, 32, 4, 2
prompt = "a red cube on a blue table"
r = lambda a: [round(v, 7) for v in a.flatten().tolist()]

# Inputs: an init picture, a mask (a rectangle off the 2-pixel latent grid), a control image.
yy, xx = np.mgrid[0:H, 0:W]
a = np.zeros((H, W, 3), np.uint8)
a[..., 0], a[..., 1], a[..., 2] = 60 + xx * 3, 90 + yy * 4, ((xx // 6 + yy // 6) % 2) * 200 + 20
init = Image.fromarray(a)
mask = Image.new("RGB", (W, H), (0, 0, 0))
ImageDraw.Draw(mask).rectangle((13, 7, 36, 24), fill=(255, 255, 255))
ctl = Image.new("RGB", (W, H), (0, 0, 0))
d = ImageDraw.Draw(ctl)
d.rectangle((5, 4, 30, 20), outline=(255, 255, 255))
d.line((0, 31, 47, 0), fill=(255, 255, 255))
for name, im in (("sd-edit-init.png", init), ("sd-edit-mask.png", mask), ("sd-edit-control.png", ctl)):
    im.save(os.path.join(td, name))

sched = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False,
                      set_alpha_to_one=False, steps_offset=1, timestep_spacing="leading")


def vae(scale):
    torch.manual_seed(31)
    v = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 32),
                      down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
                      layers_per_block=1, norm_num_groups=32, scaling_factor=scale).eval()
    with torch.no_grad():
        for p in v.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return v


def randomize(m, s, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.add_(s * torch.randn_like(p))
    return m


def controlnet(unet, seed):
    c = ControlNetModel.from_unet(unet, conditioning_embedding_out_channels=(16, 32))
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in c.named_parameters():
            if n.startswith("controlnet_"):  # the zero convolutions
                p.normal_(0, 0.1)
    return c.eval()


def tokenizer_files(d, pad=None):
    """Light reads the slow tokenizer's vocab.json / merges.txt (and the pad
    token from special_tokens_map.json)."""
    for fn in ("vocab.json", "merges.txt", "special_tokens_map.json"):
        shutil.copy(os.path.join(flux_tiny, "tokenizer", fn), d)
    if pad is not None:
        sp = os.path.join(d, "special_tokens_map.json")
        m = json.load(open(sp))
        m["pad_token"] = pad
        json.dump(m, open(sp, "w"), indent=2)


def save(model, d):
    if os.path.exists(d):
        shutil.rmtree(d)
    model.save_pretrained(d, safe_serialization=True)


def noise_for(seed):
    torch.manual_seed(seed)
    return torch.randn(1, 4, H // f, W // f)


def run(cls, comps, seed, **kw):
    """Run cls with the noise of seed injected (latents= for text-to-image /
    ControlNet, randn_tensor for the image-conditioned pipelines)."""
    n = noise_for(seed)
    mod = sys.modules[cls.__module__]
    orig = getattr(mod, "randn_tensor", None)
    if "latents" in kw:
        kw["latents"] = n.clone()
    elif orig is not None:
        mod.randn_tensor = lambda shape, generator=None, device=None, dtype=None, layout=None: n.clone()
    try:
        with torch.no_grad():
            img = cls(**comps)(prompt=prompt, height=H, width=W, num_inference_steps=steps, output_type="pt", **kw).images
    finally:
        if orig is not None:
            mod.randn_tensor = orig
    print(cls.__name__, {k: v for k, v in kw.items() if isinstance(v, (int, float))}, tuple(img.shape),
          "mean", round(img.mean().item(), 5))
    return {"noise": r(n), "image": r(img)}


def to_px(im, lo=-1.0):
    x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)[None]
    return x * 2 - 1 if lo < 0 else x


out = {"width": W, "height": H, "steps": steps, "prompt": prompt}
tok = CLIPTokenizer.from_pretrained(os.path.join(flux_tiny, "tokenizer"))
te = CLIPTextModel.from_pretrained(os.path.join(flux_tiny, "text_encoder")).eval()

# ---- SD 1.5 ----
torch.manual_seed(32)
unet_kw = dict(sample_size=16, block_out_channels=(32, 64), layers_per_block=1, norm_num_groups=32,
               down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
               cross_attention_dim=32, attention_head_dim=8)
unet = randomize(UNet2DConditionModel(in_channels=4, out_channels=4, **unet_kw).eval(), 0.02, 33)
unet9 = randomize(UNet2DConditionModel(in_channels=9, out_channels=4, **unet_kw).eval(), 0.02, 34)
cn = controlnet(unet, 35)
sv = vae(0.18215)
comps = dict(vae=sv, text_encoder=te, tokenizer=tok, unet=unet, scheduler=sched, safety_checker=None,
             feature_extractor=None, requires_safety_checker=False)
sd_dir = os.path.join(td, "sd-tiny-pipe")
StableDiffusionPipeline(**comps).save_pretrained(sd_dir, safe_serialization=True)
tokenizer_files(os.path.join(sd_dir, "tokenizer"))
save(unet9, os.path.join(sd_dir, "unet_inpaint"))
save(cn, os.path.join(sd_dir, "controlnet"))
g = 7.5
sd = {"guidance": g}
sd["t2i"] = run(StableDiffusionPipeline, comps, 41, guidance_scale=g, latents=None)
sd["i2i"] = run(StableDiffusionImg2ImgPipeline, comps, 42, guidance_scale=g, image=init, strength=0.75)
inp9 = dict(comps, unet=unet9)
sd["inpaint"] = run(StableDiffusionInpaintPipeline, inp9, 43, guidance_scale=g, image=init, mask_image=mask, strength=1.0)
sd["inpaint_075"] = run(StableDiffusionInpaintPipeline, inp9, 44, guidance_scale=g, image=init, mask_image=mask, strength=0.75)
sd["inpaint_blend"] = run(StableDiffusionInpaintPipeline, comps, 45, guidance_scale=g, image=init, mask_image=mask, strength=1.0)
cnc = dict(comps, controlnet=cn)
sd["control"] = run(StableDiffusionControlNetPipeline, cnc, 46, guidance_scale=g, image=ctl,
                    controlnet_conditioning_scale=0.8, latents=None)
# Intermediates: the inpainting latent mask and masked-image latents, and the
# ControlNet residuals of the first step (cond half).
ip = StableDiffusionInpaintPipeline(**inp9)
with torch.no_grad():
    mk = ip.mask_processor.preprocess(mask, height=H, width=W)
    ipx = ip.image_processor.preprocess(init, height=H, width=W)
    ml, mil = ip.prepare_mask_latents(mk, ipx * (mk < 0.5), 1, H, W, torch.float32, "cpu", None, False)
    pe, _ = ip.encode_prompt(prompt, "cpu", 1, False)
    sched.set_timesteps(steps)
    t0 = sched.timesteps[0]
    down, mid = cn(noise_for(46), t0, encoder_hidden_states=pe, controlnet_cond=to_px(ctl, 0),
                   conditioning_scale=0.8, return_dict=False)
sd["mask_latents"], sd["masked_image_latents"] = r(ml), r(mil)
sd["control_t0"] = int(t0)
sd["control_down"] = [r(x) for x in down]
sd["control_mid"] = r(mid)
out["sd"] = sd

# ---- SDXL ----
tok2 = CLIPTokenizer.from_pretrained(os.path.join(flux_tiny, "tokenizer"), pad_token="!")
torch.manual_seed(51)
tc = CLIPTextConfig.from_pretrained(os.path.join(flux_tiny, "text_encoder"))
te2 = randomize(CLIPTextModelWithProjection(tc).eval(), 0.0, 52)
xunet_kw = dict(sample_size=16, block_out_channels=(32, 32), layers_per_block=1, norm_num_groups=32,
                down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
                cross_attention_dim=64, attention_head_dim=(2, 4), use_linear_projection=True,
                addition_embed_type="text_time", addition_time_embed_dim=8, transformer_layers_per_block=(1, 2),
                projection_class_embeddings_input_dim=32 + 6 * 8)
torch.manual_seed(53)
xunet = randomize(UNet2DConditionModel(in_channels=4, out_channels=4, **xunet_kw).eval(), 0.02, 54)
xunet9 = randomize(UNet2DConditionModel(in_channels=9, out_channels=4, **xunet_kw).eval(), 0.02, 55)
xcn = controlnet(xunet, 56)
xv = vae(0.13025)
xcomps = dict(vae=xv, text_encoder=te, text_encoder_2=te2, tokenizer=tok, tokenizer_2=tok2, unet=xunet,
              scheduler=sched)
xd = os.path.join(td, "sdxl-tiny-pipe")
StableDiffusionXLPipeline(**xcomps).save_pretrained(xd, safe_serialization=True)
tokenizer_files(os.path.join(xd, "tokenizer"))
tokenizer_files(os.path.join(xd, "tokenizer_2"), pad="!")
save(xunet9, os.path.join(xd, "unet_inpaint"))
save(xcn, os.path.join(xd, "controlnet"))
g = 5.0
sx = {"guidance": g}
sx["t2i"] = run(StableDiffusionXLPipeline, xcomps, 61, guidance_scale=g, latents=None)
sx["i2i"] = run(StableDiffusionXLImg2ImgPipeline, xcomps, 62, guidance_scale=g, image=init, strength=0.6)
xinp9 = dict(xcomps, unet=xunet9)
sx["inpaint"] = run(StableDiffusionXLInpaintPipeline, xinp9, 63, guidance_scale=g, image=init, mask_image=mask)  # 0.9999
sx["inpaint_blend"] = run(StableDiffusionXLInpaintPipeline, xcomps, 64, guidance_scale=g, image=init, mask_image=mask,
                          strength=1.0)
sx["control"] = run(StableDiffusionXLControlNetPipeline, dict(xcomps, controlnet=xcn), 65, guidance_scale=g, image=ctl,
                    controlnet_conditioning_scale=0.8, latents=None)
out["sdxl"] = sx
json.dump(out, open(out_json, "w"))

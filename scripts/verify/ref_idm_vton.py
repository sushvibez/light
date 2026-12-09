"""Tiny-weight reference for IDM-VTON (yisol/IDM-VTON, CC BY-NC-SA 4.0).

Usage: python -I ref_idm_vton.py <light checkout> <IDM-VTON checkout>

Builds IDM-VTON's own try-on UNet (src/unet_hacked_tryon.py: 13 input
channels, the IP-Adapter Plus Resampler as encoder_hid_proj, IPAttnProcessor
on every cross-attention) and garment UNet (src/unet_hacked_garmnet.py) with
small random configs, a tiny CLIPVisionModelWithProjection and the DDPM
scheduler config of the release, then runs src/tryon_pipeline.py's
StableDiffusionXLInpaintPipeline.__call__ the way gradio_demo/app.py does
(prompt "model is wearing <desc>", garment prompt "a photo of <desc>",
strength 1, guidance 2) for 3 steps at 48 x 64, F32 on the CPU. The text
encoders, tokenizers and VAE are models/testdata/sdxl-tiny-pipe's.

Two random draws are recorded instead of seeded so Light can replay them:
the initial latents (passed as latents=) and each DDPM step's variance noise.
The VAE encodings take the posterior mean where IDM-VTON samples
(latent_dist.sample(): random; Light takes the mean). The Resampler of the
release is fixed at dim 1280, depth 4, 20 heads of 64, 16 queries; the tiny
one has dim 128, depth 1, 2 heads of 64 and 4 queries (num_tokens of the
attention processors set to match).

Writes <light>/diffusion/testdata/idm-vton-tiny/ (unet, unet_encoder,
image_encoder, scheduler) and idm-vton-tiny.json; the person, garment and
mask are the CatVTON test's PNGs, the pose map idm-vton-pose.png is new.
IDM-VTON's code targets diffusers 0.25: a few renamed imports are aliased
below before it is imported (diffusers 0.42 here).
"""
import json
import os
import shutil
import sys
import types

import numpy as np
import torch
from PIL import Image

light, idm = sys.argv[1], sys.argv[2]
td = os.path.join(light, "diffusion", "testdata")
base = os.path.join(light, "models", "testdata", "sdxl-tiny-pipe")
out = os.path.join(td, "idm-vton-tiny")

# --- diffusers 0.25 names used by IDM-VTON's modules -----------------------
import diffusers
import diffusers.models.embeddings as emb
import diffusers.pipelines.controlnet as pcn

if not hasattr(emb, "PositionNet"):
    emb.PositionNet = emb.GLIGENTextBoundingboxProjection
if not hasattr(pcn, "MultiControlNetModel"):
    from diffusers.models.controlnets.multicontrolnet import MultiControlNetModel

    pcn.MultiControlNetModel = MultiControlNetModel
for name, attrs in {
    "diffusers.models.dual_transformer_2d": ["DualTransformer2DModel"],
    "diffusers.models.lora": ["LoRALinearLayer"],
    "diffusers.models.transformer_2d": ["Transformer2DModel"],
}.items():
    try:
        __import__(name)
        mod = sys.modules[name]
    except ImportError:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    for a in attrs:
        if not hasattr(mod, a):
            if a == "Transformer2DModel":
                from diffusers.models.transformers.transformer_2d import Transformer2DModel as T

                setattr(mod, a, T)
            else:
                setattr(mod, a, type(a, (torch.nn.Module,), {}))

from diffusers.models.attention_processor import Attention as _Attention  # noqa: E402

_set_processor = _Attention.set_processor
_Attention.set_processor = lambda self, processor, _remove_lora=False: _set_processor(self, processor)

sys.path.insert(0, idm)
import ip_adapter.resampler as rs  # noqa: E402
import src.unet_hacked_tryon as uht  # noqa: E402
import src.unet_hacked_garmnet as uhg  # noqa: E402
import src.tryon_pipeline as tp  # noqa: E402
import diffusers.schedulers.scheduling_ddpm as ddpm_mod  # noqa: E402
from diffusers import AutoencoderKL, DDPMScheduler  # noqa: E402
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution  # noqa: E402
from transformers import (  # noqa: E402
    AutoTokenizer, CLIPImageProcessor, CLIPTextModel, CLIPTextModelWithProjection,
    CLIPVisionConfig, CLIPVisionModelWithProjection)

NQ = 4  # the tiny Resampler's queries (the release: 16)


def tiny_resampler(**kw):
    return rs.Resampler(dim=128, depth=1, dim_head=64, heads=2, num_queries=NQ,
                        embedding_dim=kw["embedding_dim"], output_dim=kw["output_dim"], ff_mult=4)


uht.Resampler = tiny_resampler

if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(out)

torch.manual_seed(501)
venc = CLIPVisionModelWithProjection(CLIPVisionConfig(
    hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, image_size=224,
    patch_size=16, projection_dim=16, hidden_act="gelu")).eval()
venc.save_pretrained(os.path.join(out, "image_encoder"), safe_serialization=True)

common = dict(
    block_out_channels=(32, 32), layers_per_block=1, down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
    up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), attention_head_dim=(2, 4), transformer_layers_per_block=(1, 2),
    cross_attention_dim=64, use_linear_projection=True, norm_num_groups=32, sample_size=16)
torch.manual_seed(502)
unet = uht.UNet2DConditionModel(in_channels=13, out_channels=4, addition_embed_type="text_time",
                                addition_time_embed_dim=8, projection_class_embeddings_input_dim=80,
                                encoder_hid_dim=32, encoder_hid_dim_type="ip_image_proj", **common).eval()
# The hacked UNet's attn_processors property returns None for every processor
# under diffusers 0.42, so the processors are reached through the modules.
nproc = 0
for _, mod in unet.named_modules():
    p = getattr(mod, "processor", None)
    if hasattr(p, "num_tokens"):
        p.num_tokens = NQ
        nproc += 1
assert nproc > 0, "no IP attention processors found"
torch.manual_seed(503)
garm = uhg.UNet2DConditionModel(in_channels=4, out_channels=4, **common).eval()


def perturb(m, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if "norm" in n and n.endswith("weight"):
                p.copy_(1 + 0.2 * r)
            elif n.endswith("bias"):
                p.add_(0.05 * r)
            elif "to_k_ip" in n or "to_v_ip" in n or "latents" in n:
                p.copy_(0.3 * r)


perturb(unet, 504)
perturb(garm, 505)
unet.save_pretrained(os.path.join(out, "unet"), safe_serialization=True)
garm.save_pretrained(os.path.join(out, "unet_encoder"), safe_serialization=True)
sched = DDPMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False,
                      num_train_timesteps=1000, prediction_type="epsilon", sample_max_value=1.0,
                      steps_offset=1, timestep_spacing="leading", rescale_betas_zero_snr=True)
sched.save_pretrained(os.path.join(out, "scheduler"))
json.dump({"_class_name": "StableDiffusionXLInpaintPipeline", "force_zeros_for_empty_prompt": True,
           "requires_aesthetics_score": False}, open(os.path.join(out, "model_index.json"), "w"), indent=2)

vae = AutoencoderKL.from_pretrained(os.path.join(base, "vae")).eval()
pipe = tp.StableDiffusionXLInpaintPipeline(
    vae=vae, text_encoder=CLIPTextModel.from_pretrained(os.path.join(base, "text_encoder")).eval(),
    text_encoder_2=CLIPTextModelWithProjection.from_pretrained(os.path.join(base, "text_encoder_2")).eval(),
    tokenizer=AutoTokenizer.from_pretrained(os.path.join(base, "tokenizer"), use_fast=False),
    tokenizer_2=AutoTokenizer.from_pretrained(os.path.join(base, "tokenizer_2"), use_fast=False),
    unet=unet, unet_encoder=garm, scheduler=DDPMScheduler.from_pretrained(os.path.join(out, "scheduler")),
    image_encoder=venc, feature_extractor=CLIPImageProcessor())

# --- inputs -----------------------------------------------------------------
W, H = 48, 64
rng = np.random.default_rng(506)
yy, xx = np.mgrid[0:H, 0:W]
pose = np.zeros((H, W, 3), np.float64)
body = (np.abs(xx - W / 2) < 10 + yy / 8) & (yy > 6)
pose[body] = np.stack([40 + 3 * yy, 200 - 2 * xx, 90 + 40 * np.sin(yy / 5.0)], -1)[body]
pose += rng.integers(0, 20, (H, W, 3)) * body[..., None]
Image.fromarray(np.clip(pose, 0, 255).astype(np.uint8)).save(os.path.join(td, "idm-vton-pose.png"))
person = Image.open(os.path.join(td, "catvton-person.png")).convert("RGB")
garment = Image.open(os.path.join(td, "catvton-garment.png")).convert("RGB")
mask = Image.open(os.path.join(td, "catvton-mask.png"))
pose_img = Image.open(os.path.join(td, "idm-vton-pose.png")).convert("RGB")


def to_tensor(i):  # transforms.ToTensor() then Normalize([0.5], [0.5])
    a = torch.from_numpy(np.array(i).astype(np.float32) / 255.0).permute(2, 0, 1)
    return ((a - 0.5) / 0.5)[None]


# --- recorded randomness ----------------------------------------------------
DiagonalGaussianDistribution.sample = lambda self, generator=None: self.mean
noises = []
gen = torch.Generator().manual_seed(507)


def randn_rec(shape, generator=None, device=None, dtype=None, layout=None):
    z = torch.randn(shape, generator=gen, dtype=torch.float32)
    noises.append(z.clone())
    return z


ddpm_mod.randn_tensor = randn_rec
step0 = {}
orig_step = pipe.scheduler.step


def step_rec(model_output, t, sample, *a, **k):
    if "eps" not in step0:
        step0["eps"] = model_output.clone()
    return orig_step(model_output, t, sample, *a, **k)


pipe.scheduler.step = step_rec
orig_garm = garm.forward


def garm_rec(*a, **k):
    r = orig_garm(*a, **k)
    if "feats" not in step0:
        step0["feats"] = [f.clone() for f in r[1]]
    return r


garm.forward = garm_rec
orig_proj = unet.encoder_hid_proj.forward


def proj_rec(x):
    y = orig_proj(x)
    step0.setdefault("ip_in", x.clone())
    step0.setdefault("ip", y.clone())
    return y


unet.encoder_hid_proj.forward = proj_rec

desc = "a short sleeve round neck t-shirt"
neg = "monochrome, lowres, bad anatomy, worst quality, low quality"
steps, guidance = 3, 2.0
with torch.no_grad():
    pe, npe, ppe, nppe = pipe.encode_prompt("model is wearing " + desc, num_images_per_prompt=1,
                                            do_classifier_free_guidance=True, negative_prompt=neg)
    pec, _, _, _ = pipe.encode_prompt(["a photo of " + desc], num_images_per_prompt=1,
                                      do_classifier_free_guidance=False, negative_prompt=[neg])
    torch.manual_seed(508)
    init = torch.randn(1, 4, H // 2, W // 2)
    img = pipe(prompt_embeds=pe, negative_prompt_embeds=npe, pooled_prompt_embeds=ppe,
               negative_pooled_prompt_embeds=nppe, num_inference_steps=steps, strength=1.0,
               pose_img=to_tensor(pose_img), text_embeds_cloth=pec, cloth=to_tensor(garment), mask_image=mask,
               image=person, height=H, width=W, ip_adapter_image=garment, guidance_scale=guidance,
               latents=init.clone(), output_type="pt")[0]
    # The pipeline's own preprocessing, for the latent checks.
    init_image = pipe.image_processor.preprocess(person, height=H, width=W)
    m = pipe.mask_processor.preprocess(mask, height=H, width=W)
    s = vae.config.scaling_factor
    masked_lat = vae.encode(init_image * (m < 0.5)).latent_dist.mean * s
    pose_lat = vae.encode(to_tensor(pose_img)).latent_dist.mean * s
    cloth_lat = vae.encode(to_tensor(garment)).latent_dist.mean * s

r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
feats = step0["feats"]
print("timesteps", pipe.scheduler.timesteps.tolist(), "features", len(feats), [tuple(f.shape) for f in feats],
      "ip", tuple(step0["ip"].shape), "image", tuple(img.shape), img.mean().item(), "noises", len(noises))
json.dump({"width": W, "height": H, "steps": steps, "guidance": guidance, "description": desc, "negative": neg,
           "timesteps": pipe.scheduler.timesteps.tolist(), "init": r(init), "noises": [r(z) for z in noises],
           "prompt_embeds": r(pe), "cloth_embeds": r(pec), "pooled": r(ppe),
           "masked_latent": r(masked_lat), "pose_latent": r(pose_lat), "cloth_latent": r(cloth_lat),
           "clip_hidden": r(step0["ip_in"]), "ip_tokens": r(step0["ip"]), "ip_shape": list(step0["ip"].shape),
           "features": len(feats), "feature_first": r(feats[0]), "feature_last": r(feats[-1]),
           "eps0": r(step0["eps"]), "image": r(img[0]), "image_shape": list(img[0].shape)},
          open(os.path.join(td, "idm-vton-tiny.json"), "w"))

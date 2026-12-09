#!/usr/bin/env python3
"""Tiny FitDiT reference (FitDiT's own classes, CPU, F32) for
diffusion/fitdit_test.go.

    python -I scripts/verify/ref_fitdit.py <FitDiT clone> <diffusion/testdata>

FitDiT (BoyuanJiang/FitDiT, CC BY-NC-SA 4.0: non-commercial) is virtual
try-on on SD3 Medium's MMDiT with the text stream removed: a garment DiT
(transformer_garm) runs once on the garment's VAE latents at timestep 0 and
hands every block's attention keys and values to the try-on DiT
(transformer_vton), whose image tokens attend over [own; garment] keys. The
try-on DiT's input is [noisy latents; masked-person latents; the mask]
(33 channels); a PoseGuider (convolutions over the DWPose image, then a 2 x
2 patch linear) adds to its patch tokens; the pooled conditioning is the
garment's CLIP ViT-L and bigG image embeddings. Classifier-free guidance
zeroes the garment latents and the image embeddings. Flow-matching Euler.

This script builds <testdata>/fitdit-tiny from seeded tiny components with
FitDiT's own classes (src/transformer_sd3_garm.py, transformer_sd3_vton.py,
pose_guider.py; every weight randomised, the PoseGuider's zero-initialised
output too): two 2-block transformers (4 heads of 8), a PoseGuider with
block_out_channels (4, 8, 8, 8), two CLIPVisionModelWithProjection
stand-ins (224 px, patch 32, projections 12 and 16: pooled 28), a 4-level
16-channel VAE (FitDiT's pipeline resizes the mask by 8) and the shift-3
scheduler of sd3-tiny-pipe. It runs StableDiffusion3TryOnPipeline for 3
steps at guidance 2 on a 64 x 96 person, garment, mask and pose image from
explicit latents. The VAE encodings take the posterior mean where FitDiT
samples (latent_dist.sample(): random; Light takes the mean). Writes
fitdit-tiny/ref.json.
"""
import json, math, os, shutil, sys

fitdit, td = sys.argv[1:3]
sys.path.insert(0, fitdit)

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from transformers import CLIPImageProcessorPil, CLIPVisionConfig, CLIPVisionModelWithProjection

from src.pipeline_stable_diffusion_3_tryon import StableDiffusion3TryOnPipeline
from src.pose_guider import PoseGuider
from src.transformer_sd3_garm import SD3Transformer2DModel as Garm
from src.transformer_sd3_vton import SD3Transformer2DModel as Vton

out = os.path.join(td, "fitdit-tiny")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(out)
shutil.copytree(os.path.join(td, "sd3-tiny-pipe", "scheduler"), os.path.join(out, "scheduler"))

torch.manual_seed(1201)
# FitDiT's pipeline resizes the mask by 8 (F.interpolate(mask, (H // 8, W // 8))): a 4-level VAE.
AutoencoderKL(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 4,
              up_block_types=["UpDecoderBlock2D"] * 4, block_out_channels=[32] * 4, layers_per_block=1,
              latent_channels=16, norm_num_groups=32, use_quant_conv=False, use_post_quant_conv=False,
              scaling_factor=1.5305, shift_factor=0.0609).save_pretrained(os.path.join(out, "vae"))


def randomize(m, s=1.0):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                fan = p[0].numel()
                p.copy_(s * torch.randn_like(p) / math.sqrt(fan))
            else:
                p.copy_(0.1 * torch.randn_like(p))
    return m.eval()


cfg = dict(sample_size=8, patch_size=2, num_layers=2, attention_head_dim=8, num_attention_heads=4,
           joint_attention_dim=32, caption_projection_dim=32, pooled_projection_dim=28, out_channels=16,
           pos_embed_max_size=16)
garm = randomize(Garm(in_channels=16, **cfg))
vton = randomize(Vton(in_channels=33, **cfg))
garm.save_pretrained(os.path.join(out, "transformer_garm"))
vton.save_pretrained(os.path.join(out, "transformer_vton"))
pose = randomize(PoseGuider(conditioning_embedding_channels=32, conditioning_channels=3, block_out_channels=(4, 8, 8, 8)))
os.makedirs(os.path.join(out, "pose_guider"))
torch.save(pose.state_dict(), os.path.join(out, "pose_guider", "diffusion_pytorch_model.bin"))
encs = []
for name, hid, proj, act in (("image_encoder_large", 16, 12, "quick_gelu"), ("image_encoder_bigG", 24, 16, "gelu")):
    c = CLIPVisionConfig(hidden_size=hid, intermediate_size=2 * hid, num_hidden_layers=2, num_attention_heads=2,
                         image_size=224, patch_size=32, projection_dim=proj, hidden_act=act)
    e = randomize(CLIPVisionModelWithProjection(c))
    e.save_pretrained(os.path.join(out, name), safe_serialization=True)
    encs.append(e)

vae = AutoencoderKL.from_pretrained(os.path.join(out, "vae")).eval()
sched = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(out, "scheduler"))


class Pipe(StableDiffusion3TryOnPipeline):
    def prepare_image_latents(self, image):  # the posterior mean (FitDiT samples)
        z = self.vae.encode(image).latent_dist.mode()
        return (z - self.vae.config.shift_factor) * self.vae.config.scaling_factor


pipe = Pipe(scheduler=sched, vae=vae, transformer_garm=garm, transformer_vton=vton, pose_guider=pose,
            image_encoder_large=encs[0], image_encoder_bigG=encs[1])
# FitDiT pins transformers 4.39.3, whose CLIPImageProcessor resizes with PIL;
# transformers 5's resizes with torchvision (pixels differ by 0.015).
pipe.vit_processing = CLIPImageProcessorPil()

W, H = 64, 96
rng = np.random.default_rng(1202)
yy, xx = np.mgrid[0:H, 0:W]
person = np.stack([120 + 80 * np.sin(xx / 4.0), 60 + 2 * yy, 200 - 3 * xx], -1) + rng.integers(0, 30, (H, W, 3))
garment = np.stack([200 - 2 * yy, 50 + 3 * xx, 90 + 60 * np.cos(yy / 3.0)], -1) + rng.integers(0, 30, (H, W, 3))
posei = np.zeros((H, W, 3))
posei[20:80, 28:36] = (255, 0, 85)
posei[28:34, 12:52] = (0, 255, 170)
posei += rng.integers(0, 20, (H, W, 3))
mask = np.zeros((H, W), np.uint8)
mask[24:80, 12:52] = 255
for n, a in (("person", person), ("garment", garment), ("pose", posei)):
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(os.path.join(out, n + ".png"))
Image.fromarray(mask).save(os.path.join(out, "mask.png"))
ld = lambda n: Image.open(os.path.join(out, n + ".png"))
person_i, garment_i, pose_i, mask_i = ld("person").convert("RGB"), ld("garment").convert("RGB"), ld("pose").convert("RGB"), ld("mask").convert("L")

rec = {}
vf = vton.forward


def vton_hook(*a, **k):
    o = vf(*a, **k)
    if "eps" not in rec:
        rec["vton_in"] = k["hidden_states"].clone()
        rec["pose_fea"] = k["pose_cond"].clone()
        rec["pooled"] = k["pooled_projections"].clone()
        rec["ref_key"] = [x.clone() for x in k["ref_key"]]
        rec["ref_value"] = [x.clone() for x in k["ref_value"]]
        rec["eps"] = o[0].clone()
    return o


vton.forward = vton_hook
steps, guidance = 3, 2.0
torch.manual_seed(1203)
init = torch.randn(1, 16, H // 8, W // 8)
with torch.no_grad():
    lat = pipe(height=H, width=W, num_inference_steps=steps, guidance_scale=guidance, latents=init.clone(),
               cloth_image=garment_i, model_image=person_i, mask=mask_i, pose_image=pose_i, output_type="latent").images
    rec2 = dict(rec)
    rec.clear()
    img = pipe(height=H, width=W, num_inference_steps=steps, guidance_scale=guidance, latents=init.clone(),
               cloth_image=garment_i, model_image=person_i, mask=mask_i, pose_image=pose_i, output_type="pt").images
u, c = rec2["eps"].chunk(2)
eps0 = u + guidance * (c - u)
r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
vin = rec2["vton_in"]
print("sigmas", sched.sigmas.tolist(), "vton in", tuple(vin.shape), "ref key", tuple(rec2["ref_key"][0].shape),
      "image", tuple(img.shape), float(img.mean()))
json.dump({"width": W, "height": H, "steps": steps, "guidance": guidance, "sigmas": sched.sigmas.tolist(),
           "init": r(init), "init_shape": list(init.shape),
           "pooled": r(rec2["pooled"]),                  # (2, 28): zeros, then [ViT-L; bigG]
           "masked_latent": r(vin[1, 16:32]),            # (16, h, w)
           "mask_latent": r(vin[1, 32:33]),              # (1, h, w)
           "pose_fea": r(rec2["pose_fea"][1]),           # (N, D)
           "ref_key0": r(rec2["ref_key"][0]),            # (2, Ng, D): uncond, cond
           "ref_value1": r(rec2["ref_value"][1]),
           "eps0": r(eps0), "latents": r(lat), "image": r(img[0]), "image_shape": list(img[0].shape)},
          open(os.path.join(out, "ref.json"), "w"))

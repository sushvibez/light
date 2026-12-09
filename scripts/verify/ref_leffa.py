#!/usr/bin/env python3
"""Leffa virtual try-on reference (Leffa's own classes, CPU, F32) for
models/leffa_test.go.

    python -I scripts/verify/ref_leffa.py <Leffa checkout> <sd tiny pipe> <out dir>

Leffa (franciszzj/Leffa, code and weights MIT; trained on VITON-HD /
DressCode, research datasets) is SD 1.5 inpainting with two UNets and no
text: a reference UNet (unet_encoder, 4 input channels) runs on the
garment's latent and hands every transformer block's norm1 output to the
same block of the generative UNet (12 input channels: noisy latent, mask,
masked person latent, DensePose pixels), whose self-attention keys and
values are its own tokens followed by the reference's. Both UNets skip
their cross-attention (SkipAttnProcessor returns its input: each block
adds norm2(x)). Classifier-free guidance on the garment (unconditional: a
zero garment latent) followed by rescale_noise_cfg with guidance_rescale =
guidance_scale, as Leffa's pipeline passes it; DDPMScheduler (leading
timesteps, steps_offset 1, fixed_small variance).

This script writes <out dir> as a Leffa checkpoint layout:
stable-diffusion-inpainting/{unet,vae,scheduler}/config.json (a tiny
three-level UNet; the tiny VAE config of models/testdata/sd-tiny-pipe;
Leffa's own scheduler config) and virtual_tryon.pth, LeffaModel's
state dict with every parameter randomised (seeded), saved with
torch.save as Leffa's checkpoints are. It then runs LeffaPipeline.__call__
on a 48 x 64 person, garment, mask and DensePose image for 3 steps at
guidance 2.5, twice: ref_acceleration off and on. The VAE encodings take
the posterior mean where Leffa samples (Light takes the mean); the initial
noise and the DDPM variance noise are recorded (the scheduler's generator
replayed).
"""
import json, os, shutil, sys, types

import numpy as np
import torch
from PIL import Image

leffa_root, sd, out_dir = sys.argv[1:4]
sys.path.insert(0, leffa_root)
from leffa.model import LeffaModel  # noqa: E402
from leffa.pipeline import LeffaPipeline  # noqa: E402
from leffa.transform import LeffaTransform  # noqa: E402

torch.set_grad_enabled(False)
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
base = os.path.join(out_dir, "stable-diffusion-inpainting")
for sub in ("unet", "vae", "scheduler"):
    os.makedirs(os.path.join(base, sub))
shutil.copy(os.path.join(sd, "vae", "config.json"), os.path.join(base, "vae", "config.json"))
unet_cfg = json.load(open(os.path.join(sd, "unet_inpaint", "config.json")))
unet_cfg.update({
    "block_out_channels": [32, 32, 32],
    "down_block_types": ["CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"],
    "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"],
    "attention_head_dim": 4,
    "cross_attention_dim": 16,
    "in_channels": 9,
})
json.dump(unet_cfg, open(os.path.join(base, "unet", "config.json"), "w"), indent=2)
# franciszzj/Leffa's stable-diffusion-inpainting/scheduler/scheduler_config.json
json.dump({"_class_name": "DDIMScheduler", "_diffusers_version": "0.6.0.dev0", "beta_end": 0.012,
           "beta_schedule": "scaled_linear", "beta_start": 0.00085, "clip_sample": False,
           "num_train_timesteps": 1000, "set_alpha_to_one": False, "steps_offset": 1,
           "trained_betas": None, "skip_prk_steps": True},
          open(os.path.join(base, "scheduler", "scheduler_config.json"), "w"), indent=2)

torch.manual_seed(501)  # before LeffaModel: its default init is part of the weights
model = LeffaModel(pretrained_model_name_or_path=base, pretrained_model="", dtype="float32").eval()
for name, p in model.named_parameters():
    if name.endswith("bias") or "norm" in name:
        p.copy_(p + 0.1 * torch.randn_like(p))
    else:
        p.copy_(0.5 * p + 0.15 * torch.randn_like(p) / max(1, p[0].numel()) ** 0.5)
ck = os.path.join(out_dir, "virtual_tryon.pth")
torch.save(model.state_dict(), ck)
print("state dict", len(model.state_dict()), "tensors,", os.path.getsize(ck), "bytes;",
      "gen conv_in", tuple(model.unet.conv_in.weight.shape), "ref conv_in", tuple(model.unet_encoder.conv_in.weight.shape))

W, H = 48, 64
rng = np.random.default_rng(502)
yy, xx = np.mgrid[0:H, 0:W]
person = np.stack([120 + 80 * np.sin(xx / 4.0), 60 + 2 * yy, 200 - 3 * xx], -1) + rng.integers(0, 30, (H, W, 3))
garment = np.stack([200 - 2 * yy, 50 + 3 * xx, 90 + 60 * np.cos(yy / 3.0)], -1) + rng.integers(0, 30, (H, W, 3))
mask = np.zeros((H, W), np.uint8)
mask[18:50, 8:40] = 255
dp = np.zeros((H, W, 3), np.uint8)  # a DensePose-like part map: flat coloured regions
dp[10:58, 12:36] = (40, 90, 200)
dp[20:44, 6:42] = (220, 160, 30)
dp[44:60, 14:34] = (90, 220, 120)
for n, a in (("person", person), ("garment", garment), ("mask", mask), ("densepose", dp)):
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, n + ".png"))
ld = lambda n: Image.open(os.path.join(out_dir, n + ".png"))
data = LeffaTransform(height=H, width=W)({"src_image": [ld("person").convert("RGB")], "ref_image": [ld("garment").convert("RGB")],
                                          "mask": [ld("mask")], "densepose": [ld("densepose").convert("RGB")]})

pipe = LeffaPipeline(model=model, device="cpu")
vae = model.vae
enc_orig = vae.encode
latents = []


def enc_mean(x):  # latent_dist.sample() -> the posterior mean
    m = enc_orig(x).latent_dist.mode()
    latents.append(m * vae.config.scaling_factor)
    return types.SimpleNamespace(latent_dist=types.SimpleNamespace(sample=lambda: m))


vae.encode = enc_mean
sched = model.noise_scheduler
step_orig = sched.step


def run(steps, guidance, accel, seed):
    rec = {"eps": [], "x": []}

    # LeffaPipeline passes the generator only to a step whose signature
    # names it (prepare_extra_step_kwargs inspects it); without it the
    # variance noise would come from the global generator.
    def step(model_output, t, sample, generator=None, **kw):
        rec["eps"].append(model_output.clone())
        rec["x"].append(sample.clone())
        out = step_orig(model_output, t, sample, generator=generator, **kw)
        rec["last"] = out[0].clone()
        return out

    sched.step = step
    latents.clear()
    torch.manual_seed(seed)  # randn_like(masked_image_latent): the global generator
    gen = torch.Generator().manual_seed(seed + 1)
    pil = pipe(src_image=data["src_image"], ref_image=data["ref_image"], mask=data["mask"], densepose=data["densepose"],
               ref_acceleration=accel, num_inference_steps=steps, guidance_scale=guidance, generator=gen)[0][0]
    sched.step = step_orig
    g2 = torch.Generator().manual_seed(seed + 1)  # DDPMScheduler.step draws randn_tensor(shape, generator) once per step (t > 0)
    noises = [torch.randn(rec["x"][0].shape, generator=g2) for _ in range(steps)]
    assert torch.equal(g2.get_state(), gen.get_state()), "the pipeline's generator drew other noise"
    img = (vae.decode(rec["last"] / vae.config.scaling_factor).sample / 2 + 0.5).clamp(0, 1)
    diff = np.abs(np.array(pil).astype(np.float32) - img[0].permute(1, 2, 0).numpy() * 255).max()
    print("accel", accel, "timesteps", sched.timesteps.tolist(), "image mean", img.mean().item(), "pil vs float", diff)
    assert diff <= 1.0
    r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
    return {"steps": steps, "guidance": guidance, "ref_acceleration": accel, "timesteps": sched.timesteps.tolist(),
            "init": r(rec["x"][0]), "init_shape": list(rec["x"][0].shape), "noises": [r(z) for z in noises],
            "masked_latent": r(latents[0]), "ref_latent": r(latents[1]), "eps0": r(rec["eps"][0]),
            "image": r(img[0]), "image_shape": list(img[0].shape)}


out = {"width": W, "height": H, "runs": [run(3, 2.5, False, 503), run(3, 2.5, True, 505)]}
json.dump(out, open(os.path.join(out_dir, "ref.json"), "w"))

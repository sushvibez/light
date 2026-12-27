"""CogVideoX-5B-I2V and 1.5-5B-I2V (zai-org/CogVideoX-5b-I2V,
zai-org/CogVideoX1.5-5B-I2V) on real weights with diffusers'
CogVideoXImageToVideoPipeline, for diffusion/cogvideox_i2v_real_test.go.

usage: ref_cogvideox_i2v_real.py <I2V folder> <image> <out dir> [steps [options...]]

options: "dpm"; <width>x<height>x<frames>; "tiled"; prompt=<text>

Image to video at 720x480, 49 frames (or the size given; the image resized
by the pipeline), guidance 6 with dynamic CFG, seed 42, BF16 as the release
runs it, with the release's scheduler or, with "dpm", CogVideoXDPMScheduler
on the same config. CogVideoX 1.5 pads the latent frames at the front to
whole temporal patches (the noise and the transformer's inputs hold the
padding; the decode drops it) and adds the ofs embedding (2) to the
timestep's. With "tiled" both VAE decodes run with enable_tiling()'s
defaults (1.5 at 1360x768); the image's encode stays whole, as Light's.
Writes to <out>: cog.ref.safetensors, cog.ref.json, frames_bf16.npy
((1, 3, F, H, W) in [0, 1]), cog_ref.mp4, and without "dpm" frames_f32.npy
(the VAE at F32 on the final latents):

  ids, neg_ids          the prompt's and the empty negative's T5 ids
  pos_bf16, neg_bf16    the T5 states at BF16, as run
  pixels                the preprocessed image (1, 3, 480, 720) in [-1, 1]
  mom_bf16, mom_f32     the VAE encoder's posterior parameters at BF16 / F32
  image_eps             the posterior sample's noise draw
  image_latents         the image latents (1, 13, 16, 60, 90 at 720x480) the pipeline built
  noise                 the initial latents, BF16-rounded
  x_<i>                 the latents going into step i (every step)
  in_<i>                the transformer's input (latents + image latents) at TF_STEPS
  cond_<i>, uncond_<i>  the transformer's predictions at steps in TF_STEPS
  cond32_<i>            the conditional prediction at F32 (not with "dpm")
  draw_<k>              with "dpm", the solver's noise draws in order
  old_<i>               with "dpm", the previous x0 handed to the step at TF_STEPS
  latents               the final latents (before 1 / scaling_factor)
"""
import gc
import json
import os
import re
import sys
import time

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

import diffusers.models.autoencoders.vae as vae_mod
import diffusers.schedulers.scheduling_dpm_cogvideox as dpm_mod
from diffusers import CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline, CogVideoXTransformer3DModel
from diffusers.utils import export_to_video

repo, image_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 50
opts = sys.argv[5:]
dpm, tiled = "dpm" in opts, "tiled" in opts
size = next(([int(v) for v in o.split("x")] for o in opts if re.fullmatch(r"\d+x\d+x\d+", o)), [720, 480, 49])
prompt = next((o[len("prompt="):] for o in opts if o.startswith("prompt=")),
              "An astronaut hatching from an egg, on the surface of the moon, the darkness and depth of space realised "
              "in the background. High quality, ultrarealistic detail and breath-taking movie-like camera shot.")
os.makedirs(out, exist_ok=True)
dev, bf = "cuda", torch.bfloat16
(W, H, frames), g, seed = size, 6.0, 42
TF_STEPS = [0, 1, steps // 2, steps - 1]
ref, timing = {}, {}


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def free():
    gc.collect()
    torch.cuda.empty_cache()


pipe = CogVideoXImageToVideoPipeline.from_pretrained(repo, torch_dtype=bf)
if dpm:
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config)
sched_class = type(pipe.scheduler).__name__
tok = pipe.tokenizer
enc_ids = lambda s: tok(s, padding="max_length", max_length=226, truncation=True, add_special_tokens=True,
                        return_tensors="pt").input_ids
ref["ids"], ref["neg_ids"] = enc_ids(prompt)[0], enc_ids("")[0]
with torch.no_grad():
    pipe.text_encoder.to(dev)
    pos, neg = pipe.encode_prompt(prompt, "", do_classifier_free_guidance=True, num_videos_per_prompt=1,
                                  max_sequence_length=226, device=dev, dtype=bf)
pipe.text_encoder.to("cpu")
pipe.text_encoder = None
free()
ref["pos_bf16"], ref["neg_bf16"] = pos.float().cpu(), neg.float().cpu()

pipe.transformer.to(dev)
pipe.vae.to(dev)
image = Image.open(image_path).convert("RGB")
px = pipe.video_processor.preprocess(image, height=H, width=W)
ref["pixels"] = px.float().cpu()
with torch.no_grad():
    ref["mom_bf16"] = pipe.vae.encode(px.to(dev, bf).unsqueeze(2)).latent_dist.parameters.float().cpu()
F, h, w = (frames - 1) // 4 + 1, H // 8, W // 8
# CogVideoX 1.5: the latent frames padded at the front to whole temporal patches, dropped before the decode.
pt = pipe.transformer.config.patch_size_t or 1
extra = (pt - F % pt) % pt
F += extra
fps = 16 if pt > 1 else 8
ofs = 2.0 if pipe.transformer.config.ofs_embed_dim else None
noise = torch.randn((1, F, 16, h, w), generator=torch.Generator("cpu").manual_seed(seed)).to(bf)
ref["noise"] = noise.float()

calls, draws, captured, olds = [], [], {}, {}
orig_forward, orig_prep = pipe.transformer.forward, pipe.prepare_latents
orig_vae_randn, orig_dpm_randn = vae_mod.randn_tensor, dpm_mod.randn_tensor


def recording_forward(*a, **k):
    o = orig_forward(*a, **k)
    calls.append((k["hidden_states"], k["timestep"], o[0] if isinstance(o, tuple) else o.sample))
    return o


def vae_randn(*a, **k):
    r = orig_vae_randn(*a, **k)
    captured["image_eps"] = r.float().cpu()
    return r


def dpm_randn(*a, **k):
    r = orig_dpm_randn(*a, **k)
    draws.append(r.float().cpu())
    return r


def prep(*a, **k):
    lat, il = orig_prep(*a, **k)
    captured["image_latents"] = il.float().cpu()
    return lat, il


if dpm:
    orig_step = pipe.scheduler.step

    def step(model_output, old, *a, **k):
        i = len(calls) - 1
        if i in TF_STEPS and old is not None:
            olds[i] = old.float().cpu()
        return orig_step(model_output, old, *a, **k)

    pipe.scheduler.step = step

pipe.transformer.forward, pipe.prepare_latents = recording_forward, prep
vae_mod.randn_tensor, dpm_mod.randn_tensor = vae_randn, dpm_randn
t0 = time.time()
with torch.no_grad():
    lat = pipe(image=image, prompt_embeds=pos, negative_prompt_embeds=neg, height=H, width=W, num_frames=frames,
               num_inference_steps=steps, guidance_scale=g, use_dynamic_cfg=True, latents=noise.to(dev),
               generator=torch.Generator(dev).manual_seed(seed), output_type="latent", return_dict=False)[0]
torch.cuda.synchronize()
timing["loop_s"] = time.time() - t0
pipe.transformer.forward, pipe.prepare_latents = orig_forward, orig_prep
vae_mod.randn_tensor, dpm_mod.randn_tensor = orig_vae_randn, orig_dpm_randn
ts = [int(c[1][0]) for c in calls]
assert len(calls) == steps, f"{len(calls)} transformer calls for {steps} steps"
ref["image_eps"], ref["image_latents"] = captured["image_eps"], captured["image_latents"]
for i, (x, t, o) in enumerate(calls):
    ref[f"x_{i}"] = x[:1, :, :16].float().cpu()  # the batch is [uncond, cond] with the same latents
    if i in TF_STEPS:
        ref[f"in_{i}"] = x[:1].float().cpu()
        ref[f"uncond_{i}"], ref[f"cond_{i}"] = o[0:1].float().cpu(), o[1:2].float().cpu()
for k, d in enumerate(draws):
    ref[f"draw_{k}"] = d
for i, o in olds.items():
    ref[f"old_{i}"] = o
ref["latents"] = lat.float().cpu()
del calls
print(f"{sched_class}: {steps} steps in {timing['loop_s']:.0f} s, timesteps {ts[:3]}...{ts[-1]}, "
      f"{len(draws)} noise draws", flush=True)
mean, logvar = ref["mom_bf16"].chunk(2, dim=1)
il = mean + torch.exp(0.5 * logvar.clamp(-30, 20)) * ref["image_eps"]
il = il / pipe.vae_scaling_factor_image if pipe.vae.config.invert_scale_latents else il * pipe.vae_scaling_factor_image
print(f"image latents from the recorded draw: {rel(il.permute(0, 2, 1, 3, 4), ref['image_latents'][:, :1]):.3g}",
      flush=True)

if tiled:
    pipe.vae.enable_tiling()  # after the loop: the image's encode stays whole
t0 = time.time()
with torch.no_grad():
    vid = pipe.decode_latents(lat[:, extra:].to(bf))
timing["decode_bf16_s"] = time.time() - t0
v16 = ((vid.float() + 1) / 2).clamp(0, 1).cpu()
np.save(os.path.join(out, "frames_bf16.npy"), v16.numpy().astype(np.float32))
export_to_video(list(v16[0].permute(1, 2, 3, 0).numpy()), os.path.join(out, "cog_ref.mp4"), fps=fps)
del vid
pipe.transformer.to("cpu")
pipe.transformer = None
free()

if not dpm:
    with torch.no_grad():
        tr32 = CogVideoXTransformer3DModel.from_pretrained(os.path.join(repo, "transformer"),
                                                           torch_dtype=torch.float32).to(dev).eval()
        pipe.transformer = tr32
        rope = pipe._prepare_rotary_positional_embeddings(H, W, F, torch.device(dev))
        pipe.transformer = None
        for i in TF_STEPS:
            y = tr32(hidden_states=ref[f"in_{i}"].to(dev), encoder_hidden_states=ref["pos_bf16"].to(dev),
                     timestep=torch.tensor([ts[i]], device=dev), image_rotary_emb=rope,
                     ofs=None if ofs is None else torch.full((1,), ofs, device=dev), return_dict=False)[0]
            ref[f"cond32_{i}"] = y.float().cpu()
            print(f"step {i}: BF16 cond prediction {rel(ref[f'cond_{i}'], y.cpu()):.4g} from F32", flush=True)
        del tr32, y
    free()

    pipe.vae.to(torch.float32)
    pipe.vae.use_tiling = False  # the whole encode, as the run's
    with torch.no_grad():
        ref["mom_f32"] = pipe.vae.encode(px.to(dev).unsqueeze(2)).latent_dist.parameters.float().cpu()
    pipe.vae.use_tiling = tiled
    print(f"VAE encoder: BF16 posterior parameters {rel(ref['mom_bf16'], ref['mom_f32']):.4g} from F32", flush=True)
    t0 = time.time()
    with torch.no_grad():
        vid = pipe.decode_latents(lat[:, extra:].float())
    timing["decode_f32_s"] = time.time() - t0
    v32 = ((vid.float() + 1) / 2).clamp(0, 1).cpu()
    np.save(os.path.join(out, "frames_f32.npy"), v32.numpy().astype(np.float32))
    print(f"VAE: BF16 frames {float((v16 - v32).abs().mean()):.4g} from F32 on average", flush=True)

save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "cog.ref.safetensors"))
with open(os.path.join(out, "cog.ref.json"), "w") as f:
    json.dump({"pipe": repo, "prompt": prompt, "image": os.path.abspath(image_path), "width": W, "height": H,
               "frames": frames, "steps": steps, "guidance": g, "seed": seed, "fps": fps, "timesteps": ts,
               "tf_steps": TF_STEPS, "scheduler": sched_class, "draws": len(draws), "vae_tiling": tiled, "ofs": ofs,
               "scaling_factor": pipe.vae.config.scaling_factor, "timing": timing}, f, indent=1)
print("done", tuple(v16.shape), timing)

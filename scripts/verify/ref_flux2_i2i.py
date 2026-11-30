#!/usr/bin/env python3
"""FLUX.2 image-to-image (SDEdit) reference for diffusion/flux2_i2i_test.go.

    .venv/bin/python scripts/verify/ref_flux2_i2i.py <diffusion/testdata> <out.json>

diffusers has no Flux2 img2img pipeline, so this runs FluxImg2ImgPipeline's
recipe through the real Flux2KleinPipeline / Flux2Pipeline: the init image
(flux2-ref.png, 80 x 64, no resize) is VAE-encoded the pipeline's own way
(_encode_vae_image: mode, 2 x 2 patchify, batch norm), noised with
scale_noise at the strength point, and the pipeline runs from those latents
with its scheduler's schedule cut after set_timesteps (FluxImg2ImgPipeline's
get_timesteps: t_start = int(n - n * strength)). Both tiny pipelines (flux2-tiny-pipe = klein
with CFG, flux2dev-tiny-pipe = dev with embedded guidance) are reloaded
from disk at F32 on the CPU.
"""
import functools, json, os, sys
import numpy as np
import torch
from PIL import Image
from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Pipeline,
                       Flux2Transformer2DModel)
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, Qwen3ForCausalLM

td, out_json = sys.argv[1], sys.argv[2]
W, H, steps, strength = 80, 64, 4, 0.6
init = Image.open(os.path.join(td, "flux2-ref.png")).convert("RGB")


def cut_schedule(sched, start):
    orig = sched.set_timesteps

    @functools.wraps(orig)
    def set_timesteps(*a, **k):
        orig(*a, **k)
        sched.timesteps = sched.timesteps[start:]
        sched.sigmas = sched.sigmas[start:]
    sched.set_timesteps = set_timesteps


def run(pipe, seed, **kw):
    # FluxImg2ImgPipeline.get_timesteps (float strength point, unlike SD's int).
    start = int(max(steps - min(steps * strength, steps), 0))
    px = torch.from_numpy(np.asarray(init, dtype=np.float32) / 255 * 2 - 1).permute(2, 0, 1)[None]
    torch.manual_seed(seed)
    noise = torch.randn(1, 16, H // 4, W // 4)
    with torch.no_grad():
        z = pipe._encode_vae_image(px, None)
        # Schedule as the pipeline builds it, to read the strength sigma.
        from diffusers.pipelines.flux2.pipeline_flux2 import compute_empirical_mu
        mu = compute_empirical_mu(image_seq_len=(H // 4) * (W // 4), num_steps=steps)
        pipe.scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
        s = pipe.scheduler.sigmas[start]
        lat = s * noise + (1 - s) * z
        cut_schedule(pipe.scheduler, start)
        img = pipe(height=H, width=W, num_inference_steps=steps, latents=lat, output_type="pt", **kw).images
    print(type(pipe).__name__, "start", start, "sigma", float(s), "image", tuple(img.shape), "mean", img.mean().item())
    r = lambda a: [round(v, 7) for v in a.flatten().tolist()]
    return {"noise": r(noise), "noise_shape": list(noise.shape), "image": r(img), "start": start}


klein = os.path.join(td, "flux2-tiny-pipe")
kp = Flux2KleinPipeline.from_pretrained(
    klein, tokenizer=AutoTokenizer.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="tokenizer"),
    text_encoder=Qwen3ForCausalLM.from_pretrained(os.path.join(klein, "text_encoder"), dtype=torch.float32),
    torch_dtype=torch.float32)
k = run(kp, 11, prompt="a red cube on a blue table", guidance_scale=3.0, max_sequence_length=40,
        text_encoder_out_layers=(1, 2, 3))
dev = os.path.join(td, "flux2dev-tiny-pipe")
# Component by component: the fixture's model_index names the encoder by the Auto class.
dp = Flux2Pipeline(
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(dev, subfolder="scheduler"),
    vae=AutoencoderKLFlux2.from_pretrained(dev, subfolder="vae"),
    transformer=Flux2Transformer2DModel.from_pretrained(dev, subfolder="transformer"),
    tokenizer=AutoProcessor.from_pretrained("mistralai/Mistral-Small-3.1-24B-Instruct-2503"),
    text_encoder=AutoModelForImageTextToText.from_pretrained(os.path.join(dev, "text_encoder"), dtype=torch.float32))
d = run(dp, 12, prompt="a red cube on a blue table, studio light", guidance_scale=4.0, max_sequence_length=96,
        text_encoder_out_layers=(1, 2, 3))
json.dump({"width": W, "height": H, "steps": steps, "strength": strength, "klein": k, "dev": d}, open(out_json, "w"))

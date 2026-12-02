#!/usr/bin/env python3
"""SD3.5 real-weight references (Colab GPU) for diffusion/sd35_real_test.go.

    SD3_REPO=stabilityai/stable-diffusion-3.5-medium python scripts/colab/sd35_check.py <out_dir>
    SD3_REPO=stabilityai/stable-diffusion-3.5-large-turbo python scripts/colab/sd35_check.py <out_dir>

Downloads the pipeline's diffusers folders (not the single-file checkpoint)
to <out_dir>/pipe and runs diffusers 0.42 at BF16 (TF32 off) on CUDA, with
model CPU offload when the GPU has under 40 GB:

  1. encode_prompt: the prompt / negative ("") embeddings and pooled
     projections (CLIP-L, CLIP-G, T5-XXL; SD3_MAXLEN (256) T5 tokens);
  2. StableDiffusion3Pipeline at SD3_SIZE (1024) square, SD3_STEPS steps
     (Medium 12, guidance 4.5; Large Turbo 4, no guidance) from saved noise:
     the image (saved as sd35_t2i.png too) and the step times;
  3. StableDiffusion3Img2ImgPipeline on sd35_t2i.png at strength 0.6, the
     same noise injected (randn_tensor patched) and the latent mode of the
     VAE encode (as Light): the image.

<out_dir>/sd35.ref.safetensors holds the tensors, sd35.ref.json the
settings and timings. Then, with Light on the same machine:

    LIGHT_SD35_REF=<out_dir> go test ./diffusion -run TestSD35RealMatchesDiffusers -v -timeout 1h
"""
import json, os, sys, time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import save_file
import diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3_img2img as i2i_mod
from diffusers import StableDiffusion3Img2ImgPipeline, StableDiffusion3Pipeline

REPO = os.environ.get("SD3_REPO", "stabilityai/stable-diffusion-3.5-medium")
turbo = "turbo" in REPO
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
dev = "cuda"
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
S = int(os.environ.get("SD3_SIZE", 1024))
STEPS = int(os.environ.get("SD3_STEPS", 4 if turbo else 12))
G = 1.0 if turbo else 4.5
L = int(os.environ.get("SD3_MAXLEN", 256))
STRENGTH = 0.6
PROMPT = ("a watercolour painting of a red lighthouse on a rocky shore at dawn, soft light, "
          "seagulls overhead, the words \"LIGHT\" painted on its side")

local = snapshot_download(REPO, local_dir=os.path.join(out, "pipe"),
                          allow_patterns=["model_index.json", "scheduler/*", "tokenizer*/*", "text_encoder*/*",
                                          "transformer/*", "vae/*"])
pipe = StableDiffusion3Pipeline.from_pretrained(local, torch_dtype=torch.bfloat16)
offload = torch.cuda.get_device_properties(0).total_memory < 40e9
if offload:
    pipe.enable_model_cpu_offload()
else:
    pipe.to(dev)
secs, refs = {}, {}
f32 = lambda t: t.detach().float().cpu().contiguous()

with torch.no_grad():
    t0 = time.time()
    pe, ne, pp, npool = pipe.encode_prompt(PROMPT, PROMPT, PROMPT, negative_prompt="", do_classifier_free_guidance=True,
                                           max_sequence_length=L, device=dev)
    secs["encode"] = time.time() - t0
refs.update(embeds=f32(pe), neg_embeds=f32(ne), pooled=f32(pp), neg_pooled=f32(npool))
print("embeds", tuple(pe.shape), "pooled", tuple(pp.shape), "transformer", pipe.transformer.dtype, "vae", pipe.vae.dtype, flush=True)

g = torch.Generator().manual_seed(42)
noise = torch.randn(1, 16, S // 8, S // 8, generator=g).bfloat16().float()  # the pipeline casts it to BF16
refs["noise"] = noise
step_at = []


def on_step(p, i, t, kw):
    torch.cuda.synchronize()
    step_at.append(time.time())
    return kw


emb_kw = dict(prompt_embeds=pe, pooled_prompt_embeds=pp)
if G > 1:
    emb_kw.update(negative_prompt_embeds=ne, negative_pooled_prompt_embeds=npool)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    t0 = time.time()
    img = pipe(height=S, width=S, num_inference_steps=STEPS, guidance_scale=G, latents=noise.to(dev, torch.bfloat16),
               output_type="pt", callback_on_step_end=on_step, **emb_kw).images
    secs["t2i"] = time.time() - t0
d = np.diff([t0] + step_at)
secs["t2i_steps"] = d.tolist()
secs["t2i_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
refs["t2i"] = f32(img)
png = os.path.join(out, "sd35_t2i.png")
Image.fromarray((img[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)).save(png)
print(f"t2i {STEPS} steps in {secs['t2i']:.1f}s, steps {[round(x, 2) for x in d]}, peak {secs['t2i_peak_gb']:.1f} GB",
      flush=True)

# Image-to-image: the same noise, the latent mode.
i2i_mod.retrieve_latents = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
i2i_mod.randn_tensor = lambda shape, generator=None, device=None, dtype=None: noise.to(device, dtype)
if offload:
    pipe.remove_all_hooks()
i2i = StableDiffusion3Img2ImgPipeline(**pipe.components)
i2i.transformer.to(torch.bfloat16)  # from the hooks' teardown it can come back F32
if offload:
    i2i.enable_model_cpu_offload()
else:
    i2i.to(dev)
print("transformer", i2i.transformer.dtype, "vae", i2i.vae.dtype, flush=True)
enc = i2i.vae.encode  # the image comes cast to the prompt embeddings' BF16; the VAE may be F32
i2i.vae.encode = lambda x, *a, **k: enc(x.to(i2i.vae.dtype), *a, **k)
step_at.clear()
with torch.no_grad():
    t0 = time.time()
    img2 = i2i(image=Image.open(png).convert("RGB"), height=S, width=S, num_inference_steps=STEPS, strength=STRENGTH,
               guidance_scale=G, output_type="pt", callback_on_step_end=on_step, **emb_kw).images
    secs["i2i"] = time.time() - t0
refs["i2i"] = f32(img2)
print(f"i2i strength {STRENGTH}: {secs['i2i']:.1f}s", flush=True)

save_file(refs, os.path.join(out, "sd35.ref.safetensors"))
json.dump({"repo": REPO, "prompt": PROMPT, "negative_prompt": "", "size": S, "steps": STEPS, "guidance": G,
           "max_seq_len": L, "strength": STRENGTH, "offload": offload, "gpu": torch.cuda.get_device_name(0),
           "seconds": secs}, open(os.path.join(out, "sd35.ref.json"), "w"), indent=1)
print("wrote", out, flush=True)

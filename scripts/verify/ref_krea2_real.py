#!/usr/bin/env python3
"""Real-weight Krea 2 reference for diffusion/krea2_real_test.go: diffusers'
Krea2Pipeline (0.42.1) on krea/Krea-2-Turbo (gated: accept its licence on
the Hub first), BF16 on CUDA, the whole pipeline on the card (36 GB of
weights: the diffusers folders only, not the single-file checkpoint at the
repo's root). The distilled checkpoint runs without guidance; an
undistilled one (krea/Krea-2-Raw) with the pipeline's 4.5.

    python -I scripts/verify/ref_krea2_real.py <out_dir> [repo or folder]

SIZE (default 1024x1024), STEPS (default 8, the Turbo's), PROMPT and SEED
as real_image_common.py. Writes <out_dir>/ref.safetensors and ref.json:
noise (1, 16, H/8, W/8), ids (the template's tokens), prompt_embeds (the
selected encoder states of the real tokens, (tokens, 12, 2560); the
pipeline pads the prompt to 512 and masks the pads), the packed latents
after every step (1, H/16 * W/16, 64), with the latents and model output
each step started from, and the image. REF_TEXT_F32=1 adds
prompt_embeds_f32 from the text encoder loaded again at F32.
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from diffusers import Krea2Pipeline  # noqa: E402

import real_image_common as c  # noqa: E402

PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
          "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "krea/Krea-2-Turbo"
W, H = c.size()

local = c.fetch(repo, ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"])
t0 = time.time()
pipe = Krea2Pipeline.from_pretrained(repo, torch_dtype=torch.bfloat16).to("cuda")
pipe.set_progress_bar_config(disable=True)
load_s = time.time() - t0
precision = dict(text_encoder=c.attr_dtype(pipe, "text_encoder"), transformer=c.attr_dtype(pipe, "transformer"), vae=c.attr_dtype(pipe, "vae"))
distilled = bool(pipe.config.is_distilled)
STEPS = c.steps(8 if distilled else 28)
G = 0.0 if distilled else 4.5
Z = pipe.vae.config.z_dim
noise = c.noise(1, Z, H // 8, W // 8)
packed = pipe._pack_latents(noise, 1, Z, H // 8, W // 8)

with torch.no_grad():
    states, mask = pipe.get_text_hidden_states(c.PROMPT, device="cuda")
states = states[0][mask[0]]
ids = pipe.tokenizer(PREFIX + c.PROMPT).input_ids + pipe.tokenizer(SUFFIX).input_ids
peak_enc = torch.cuda.max_memory_allocated()

rec = c.Steps(pipe.scheduler)
t0 = time.time()
with torch.no_grad():
    img = pipe(prompt=c.PROMPT, height=H, width=W, num_inference_steps=STEPS, guidance_scale=G,
               latents=packed.to("cuda", torch.bfloat16), output_type="pt").images
c.sync()
gen_s = time.time() - t0
rec.restore()
print("steps recorded", len(rec.xs), "sigmas", pipe.scheduler.sigmas.tolist())
c.save(out_dir, {"noise": noise, "ids": torch.tensor(ids), "prompt_embeds": states, "image": c.image_pt(img)},
       dict(model="krea2", repo=repo, prompt=c.PROMPT, width=W, height=H, steps=STEPS, guidance=G, distilled=distilled, seed=c.SEED,
            load_s=load_s, generate_s=gen_s, precision=precision), rec, t0, peak_enc)

if c.text_f32():
    try:
        pipe.text_encoder = c.load_f32(pipe.text_encoder, os.path.join(local, "text_encoder"))
        with torch.no_grad():
            s32, m32 = pipe.get_text_hidden_states(c.PROMPT, device="cuda")
        s32 = s32[0][m32[0]]
        # out_dtype says whether the pipeline rounded the states to its own dtype on the way out.
        c.save_extra(out_dir, {"prompt_embeds_f32": s32}, dict(
            text_encoder=c.dtype_name(pipe.text_encoder), out_dtype=c.dtype_name(s32.dtype),
            bf16_vs_f32=((states.float() - s32.float()).norm() / s32.float().norm()).item()))
    except Exception as e:  # the F32 pass is extra
        c.text_f32_skipped(out_dir, f"failed: {e!r}")

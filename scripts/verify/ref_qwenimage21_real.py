#!/usr/bin/env python3
"""Real-weight Qwen-Image 2.1 reference for diffusion/qwenimage21_real_test.go:
diffusers' QwenImage21Pipeline (0.42.1) on Qwen/Qwen-Image-2.1, BF16 on CUDA,
the whole pipeline on the card (33 GB of weights), text to image from saved
noise without guidance (true_cfg_scale 1, the model's own setting).

    python -I scripts/verify/ref_qwenimage21_real.py <out_dir> [repo or folder]

SIZE (default 1024x1024), STEPS (default 8 of the pipeline's 40), PROMPT and
SEED as real_image_common.py. Writes <out_dir>/ref.safetensors and ref.json:
noise (1, 64, H/16, W/16), ids (the templated prompt), prompt_embeds (the
last layer's states before the final norm, without the system tokens), the
packed latents after every step (1, H/16 * W/16, 64), with the latents and
model output each step started from, and the RGBA image. REF_TEXT_F32=1
adds prompt_embeds_f32 from the text encoder loaded again at F32 (34 GB
beside the pipeline).
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from diffusers import QwenImage21Pipeline  # noqa: E402

import real_image_common as c  # noqa: E402

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen-Image-2.1"
W, H = c.size()
STEPS = c.steps(8)

local = c.fetch(repo, ["model_index.json", "processor/*", "scheduler/*", "text_encoder/*", "transformer/*", "vae/*"])
t0 = time.time()
pipe = QwenImage21Pipeline.from_pretrained(repo, torch_dtype=torch.bfloat16).to("cuda")
pipe.set_progress_bar_config(disable=True)
load_s = time.time() - t0
precision = dict(text_encoder=c.attr_dtype(pipe, "text_encoder"), transformer=c.attr_dtype(pipe, "transformer"), vae=c.attr_dtype(pipe, "vae"))
C = pipe.transformer.config.in_channels
h, w = H // 16, W // 16
noise = c.noise(1, C, h, w)
packed = noise.reshape(1, C, h * w).transpose(1, 2).contiguous()

with torch.no_grad():
    embeds = pipe._get_qwen_prompt_embeds(c.PROMPT, device="cuda")[0]
ids = pipe.processor.tokenizer(pipe.prompt_template_t2i.format(c.PROMPT)).input_ids
peak_enc = torch.cuda.max_memory_allocated()
torch.cuda.reset_peak_memory_stats()

rec = c.Steps(pipe.scheduler)
t0 = time.time()
with torch.no_grad():
    img = pipe(prompt=c.PROMPT, height=H, width=W, num_inference_steps=STEPS, latents=packed.to("cuda", torch.bfloat16),
               output_type="pt").images
c.sync()
gen_s = time.time() - t0
rec.restore()
print("steps recorded", len(rec.xs), "sigmas", pipe.scheduler.sigmas.tolist())
c.save(out_dir, {"noise": noise, "ids": torch.tensor(ids), "prompt_embeds": embeds, "image": c.image_pt(img)},
       dict(model="qwenimage21", repo=repo, prompt=c.PROMPT, width=W, height=H, steps=STEPS, guidance=1.0, seed=c.SEED,
            load_s=load_s, generate_s=gen_s, peak_encode_gib=c.gib(peak_enc), precision=precision), rec, t0, peak_enc)

if c.text_f32():
    try:
        pipe.text_encoder = c.load_f32(pipe.text_encoder, os.path.join(local, "text_encoder"))
        with torch.no_grad():
            e32 = pipe._get_qwen_prompt_embeds(c.PROMPT, device="cuda")[0]
        c.save_extra(out_dir, {"prompt_embeds_f32": e32}, dict(
            text_encoder=c.dtype_name(pipe.text_encoder), out_dtype=c.dtype_name(e32.dtype),
            bf16_vs_f32=((embeds.float() - e32.float()).norm() / e32.float().norm()).item()))
    except Exception as e:  # the F32 pass is extra
        c.text_f32_skipped(out_dir, f"failed: {e!r}")

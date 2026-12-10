#!/usr/bin/env python3
"""Real-weight Ideogram 4 reference for diffusion/ideogram4_real_test.go:
diffusers' Ideogram4Pipeline (0.42.1) on ideogram-ai/ideogram-4-fp8 (gated:
accept its non-commercial licence on the Hub first), BF16 on CUDA, the
whole pipeline on the card (27.5 GB download: the Qwen3-VL-8B text encoder
8.8 GB and the two 9.3B transformers 9.3 GB each, all FP8, and the FLUX.2
VAE).

    python -I scripts/verify/ref_ideogram4_real.py <out_dir> [repo or folder]

SIZE (default 1024x1024), STEPS (default 48, the release's), PROMPT and SEED
as real_image_common.py. The guidance is the pipeline's: 7, then 3 for the
last three steps (its default schedule is for 48 steps; other step counts
get the same shape). Writes <out_dir>/ref.safetensors and ref.json: noise
(1, H/16 * W/16, 128), ids (the chat-formatted prompt's tokens),
prompt_embeds (the text features of the real tokens, (tokens, 53248); the
pipeline left-pads the prompt to 2048 tokens and masks the pads), the
packed latents after every step and the image.
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from diffusers import Ideogram4Pipeline  # noqa: E402

import real_image_common as c  # noqa: E402

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "ideogram-ai/ideogram-4-fp8"
W, H = c.size()
STEPS = c.steps(48)
MAXLEN = 2048
SCHEDULE = [7.0] * max(STEPS - 3, 0) + [3.0] * min(STEPS, 3)

c.fetch(repo, ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*",
               "unconditional_transformer/*", "vae/*"])
t0 = time.time()
pipe = Ideogram4Pipeline.from_pretrained(repo, torch_dtype=torch.bfloat16).to("cuda")
pipe.set_progress_bar_config(disable=True)
load_s = time.time() - t0
unit = pipe.vae_scale_factor * pipe.patch_size
gh, gw = H // unit, W // unit
C4 = pipe.transformer.config.in_channels
noise = c.noise(1, gh * gw, C4)

msgs = [{"role": "user", "content": [{"type": "text", "text": c.PROMPT}]}]
chat = pipe.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
ids = pipe.tokenizer(chat, add_special_tokens=False).input_ids
with torch.no_grad():
    pe, _, _, _ = pipe.encode_prompt(c.PROMPT, gh, gw, MAXLEN, "cuda")
feats = pe[0, MAXLEN - len(ids):MAXLEN].float().cpu()
del pe
peak_enc = torch.cuda.max_memory_allocated()

rec = c.Steps(pipe.scheduler)
t0 = time.time()
with torch.no_grad():
    img = pipe(prompt=c.PROMPT, height=H, width=W, num_inference_steps=STEPS, guidance_schedule=SCHEDULE,
               max_sequence_length=MAXLEN, latents=noise.to("cuda"), output_type="pt").images
c.sync()
gen_s = time.time() - t0
rec.restore()
print("steps recorded", len(rec.xs), "sigmas", pipe.scheduler.sigmas.tolist())
c.save(out_dir, {"noise": noise, "ids": torch.tensor(ids), "prompt_embeds": feats, "image": c.image_pt(img)},
       dict(model="ideogram4", repo=repo, prompt=c.PROMPT, width=W, height=H, steps=STEPS, guidance_schedule=SCHEDULE,
            seed=c.SEED, load_s=load_s, generate_s=gen_s), rec, t0, peak_enc)

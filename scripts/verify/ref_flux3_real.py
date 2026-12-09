#!/usr/bin/env python3
"""Real-weight FLUX 3 Image Klein reference for diffusion/flux3_real_test.go:
diffusers' modular Flux3DistilledModularPipeline (0.42.1) on
black-forest-labs/flux-3-image-klein, BF16 on CUDA with the VAE at F32 (as
the model card loads it), without the prompt upsampler (a separate 9B
model; the prompt goes in as the full caption, as Light takes it). The
transformer, text encoder and VAE (about 20 GB) stay on the card.

    python -I scripts/verify/ref_flux3_real.py <out_dir> [repo or folder]

SIZE (default 1024x1024), STEPS (default 8 of the model's 16), PROMPT and
SEED as real_image_common.py. Writes <out_dir>/ref.safetensors and ref.json:
noise (1, in_channels, H/16, W/16), ids (the chat template, before padding),
prompt_embeds (the stacked Qwen3-VL states of the padded prompt), the packed
latents after every step and the image.
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from diffusers import FlowMatchEulerDiscreteScheduler, ModularPipeline  # noqa: E402

import real_image_common as c  # noqa: E402

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "black-forest-labs/flux-3-image-klein"
W, H = c.size()
STEPS = c.steps(8)

c.fetch(repo, ["modular_model_index.json", "text_encoder/*", "transformer/*", "vae/*"])  # not the BFL-format files or variants/
t0 = time.time()
blocks = ModularPipeline.from_pretrained(repo).blocks
blocks.sub_blocks.pop("prompt_upsampler")
pipe = blocks.init_pipeline(repo)
pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
pipe.to("cuda")
load_s = time.time() - t0
C = pipe.transformer.config.in_channels
noise = c.noise(1, C, H // 16, W // 16)
ids = None
try:
    proc = pipe.tokenizer
    text = proc.apply_chat_template([{"role": "user", "content": c.PROMPT}], tokenize=False, add_generation_prompt=True)
    ids = torch.tensor((proc.tokenizer if hasattr(proc, "tokenizer") else proc)(text).input_ids)
except Exception as e:  # the ids are a side check
    print("ids:", e)

rec = c.Steps(getattr(pipe, "scheduler", None) or FlowMatchEulerDiscreteScheduler)
t0 = time.time()
state = pipe(prompt=c.PROMPT, height=H, width=W, num_inference_steps=STEPS, latents=noise.to("cuda", torch.bfloat16),
             output_type="pt")
c.sync()
gen_s = time.time() - t0
rec.restore()
print("steps recorded", len(rec.xs))
c.save(out_dir, {"noise": noise, "ids": ids, "prompt_embeds": state.get("prompt_embeds"), "image": c.image_pt(state.get("images"))},
       dict(model="flux3", repo=repo, prompt=c.PROMPT, width=W, height=H, steps=STEPS, guidance=0.0, seed=c.SEED,
            load_s=load_s, generate_s=gen_s), rec, t0)

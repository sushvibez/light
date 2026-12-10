#!/usr/bin/env python3
"""Real-weight MiniMax-H3-Image reference for
diffusion/minimax_h3_image_real_test.go: diffusers' modular
MiniMaxH3ImageBlocks on MiniMaxAI/MiniMax-H3-Image, BF16 on CUDA, text to
image from saved noise (six fixed steps, one output head each; guidance is
distilled in).

The model is not in a diffusers release (0.42.1): DIFFUSERS_SRC is the src
folder of a diffusers checkout that has it (eeac7c817dc16f5b65ab3bcbedd05f3c98a3055b,
as ref_minimax_h3_image.py). The H3 licence limits where its weights may
run.

    DIFFUSERS_SRC=<diffusers>/src python -I scripts/verify/ref_minimax_h3_image_real.py <out_dir> [repo or folder]

The 32B Qwen3-VL conditioner (67 GB at BF16) and the 33B DiT (66 GB) run in
turn, each alone on the card: one pipeline of the blocks before_encode and
text_encoder, freed, then one of the rest on its state, so one 96 GB card is
enough (and about 140 GB of host memory while a model loads). Only the
diffusers folders are fetched (transformer_diffusers, vae_diffusers, the
text encoder of this repo), not the original-format copies.

SIZE (default 1024x1024; the model is trained at 2048x2048), MIN_AREA
(default 1024: generate at SIZE itself, as Light's MinArea), PROMPT and
SEED as real_image_common.py. Writes <out_dir>/ref.safetensors and ref.json:
noise (1, 24, H/16, W/16), prompt_embeds and text_token_tags (the
conditioner's state), the generated rows after every step (with the rows
and model output each step started from), the final
latents (1, 24, H/16, W/16) and the image.
"""
import gc, json, os, sys, time

if os.environ.get("DIFFUSERS_SRC"):
    sys.path.insert(0, os.environ["DIFFUSERS_SRC"])
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from diffusers import MiniMaxH3Scheduler  # noqa: E402
from diffusers.modular_pipelines import MiniMaxH3ImageBlocks  # noqa: E402

import real_image_common as c  # noqa: E402

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "MiniMaxAI/MiniMax-H3-Image"
W, H = c.size()
MIN_AREA = int(os.environ.get("MIN_AREA", "1024"))
local = c.fetch(repo, ["model_index.json", "modular_model_index.json", "processor/*", "tokenizer/*", "scheduler/*",
                       "text_encoder/*", "transformer_diffusers/*", "vae_diffusers/*"])
C = json.load(open(os.path.join(local, "vae_diffusers", "config.json")))["latent_channels"]
noise = c.noise(1, C, H // 16, W // 16)


def load(pipe, heavy, light):
    """Loads the models straight onto the card where the loaders can."""
    try:
        pipe.load_components(names=heavy, dtype=torch.bfloat16, device_map="cuda")
    except (TypeError, ValueError, NotImplementedError) as e:
        print("device_map:", e, "- loading on the host first", flush=True)
        pipe.load_components(names=heavy, dtype=torch.bfloat16)
    for n in light:
        try:
            pipe.load_components(names=[n])
        except Exception as e:  # a config-less component (the scheduler) is made from its default config
            print(n, "not loaded:", e, flush=True)
    pipe.to("cuda")


def blocks_without(*names):
    b = MiniMaxH3ImageBlocks()
    for n in names:
        b.sub_blocks.pop(n)
    return b


inputs = dict(prompt=c.PROMPT, height=H, width=W, min_generation_area=MIN_AREA)
# Given again to the second pipeline (the first one's blocks do not take them).
later = dict(latents=noise.to("cuda", torch.bfloat16), generator=torch.Generator().manual_seed(c.SEED), output_type="pt")

# 1. The conditioner alone.
t0 = time.time()
enc = blocks_without("vae_encoder", "denoise", "decode").init_pipeline(repo)
load(enc, ["text_encoder"], ["tokenizer", "processor"])
load_s = time.time() - t0
precision = dict(text_encoder=c.attr_dtype(enc, "text_encoder"))
t0 = time.time()
state = enc(**inputs)
c.sync()
enc_s = time.time() - t0
embeds, tags = state.get("prompt_embeds"), state.get("text_token_tags")
print("conditioner", tuple(embeds.shape), "tags", tuple(tags.shape), f"{enc_s:.1f} s", flush=True)
del enc
gc.collect()
torch.cuda.empty_cache()
peak_enc = torch.cuda.max_memory_allocated()
torch.cuda.reset_peak_memory_stats()

# 2. The DiT, the VAE and the scheduler, on the conditioner's state.
t0 = time.time()
den = blocks_without("before_encode", "text_encoder").init_pipeline(repo)
load(den, ["transformer", "vae"], ["scheduler"])
load_s += time.time() - t0
precision.update(transformer=c.attr_dtype(den, "transformer"), vae=c.attr_dtype(den, "vae"))
rec = c.Steps(getattr(den, "scheduler", None) or MiniMaxH3Scheduler)
t0 = time.time()
for k in ("height", "width", "min_generation_area"):
    if state.get(k) is None:  # not an input of the first pipeline's blocks
        later[k] = inputs[k]
state = den(state=state, **later)
c.sync()
gen_s = time.time() - t0 + enc_s
rec.restore()
print("steps recorded", len(rec.xs))
c.save(out_dir, {"noise": noise, "prompt_embeds": embeds, "text_token_tags": tags, "latents": state.get("latents"),
                 "image": c.image_pt(state.get("images"))},
       dict(model="minimax_h3_image", repo=repo, prompt=c.PROMPT, width=W, height=H, min_area=MIN_AREA, steps=len(rec.xs),
            guidance=0.0, seed=c.SEED, load_s=load_s, generate_s=gen_s, encode_s=enc_s, peak_encode_gib=c.gib(peak_enc),
            precision=precision),
       rec, t0, peak_enc)
if c.text_f32():
    c.text_f32_skipped(out_dir, "none for MiniMax-H3-Image: its 32B conditioner at F32 (about 130 GB) does not fit the card")

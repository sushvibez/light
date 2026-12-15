#!/usr/bin/env python3
"""Real-weight GLM-Image references for diffusion/glm_image_real_test.go:
diffusers' GlmImagePipeline on zai-org/GLM-Image (MIT, a 36 GB download),
BF16 on CUDA. First text to image, then an edit of that picture.

    python -I scripts/verify/ref_glm_image_real.py <out_dir> [repo or folder]

SIZE (default 1024x1024, multiples of 32), STEPS (default 50), PROMPT, SEED
as real_image_common.py; EDIT is the edit's instruction. The whole pipeline
stays on the card from 48 GB up; a smaller one (24 GB) takes one model at a
time (enable_model_cpu_offload, which needs accelerate).

Writes <out_dir>/ref.safetensors and ref.json, and the same under
<out_dir>/edit: noise (1, 16, H/8, W/8), ids (the decoder's prompt), tokens
(the image tokens the pipeline sampled, H/32 x W/32), greedy / greedy_logits
(the first 128 greedy tokens and their logits: what Light's decoder is
compared on, since the two sides sample differently), prompt_embeds and
negative_embeds (the glyph encoder's states), the latents and model output of
every step, and the image; edit/ also has img0 (H, W, 3 bytes) and codes
(its image tokens).
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from diffusers import GlmImagePipeline  # noqa: E402
from PIL import Image  # noqa: E402

import real_image_common as c  # noqa: E402

EDIT = os.environ.get("EDIT", "Make it night, with a full moon in the sky, and change the sign to read \"GO\"")
GREEDY = 128

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "zai-org/GLM-Image"
W, H = c.size()
STEPS, G = c.steps(50), 1.5
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # the CPU only to try the script on the tiny pipeline

c.fetch(repo, None)
t0 = time.time()
pipe = GlmImagePipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
if DEV == "cpu" or torch.cuda.get_device_properties(0).total_memory > 48 * 2**30:
    pipe.to(DEV)
else:
    pipe.enable_model_cpu_offload()
pipe.set_progress_bar_config(disable=True)
load_s = time.time() - t0
precision = dict(text_encoder=c.attr_dtype(pipe, "text_encoder"), transformer=c.attr_dtype(pipe, "transformer"), vae=c.attr_dtype(pipe, "vae"))

ar = pipe.vision_language_encoder
CODES = ar.config.vq_config.num_embeddings
generate, last = ar.generate, {}


def compat():
    """diffusers 0.42.1 passes the concatenated features to
    get_image_tokens, which transformers now wants as a list of grids."""
    feats = ar.model.get_image_features

    def get_image_features(pixel_values, grids=None, **k):
        if grids is None:
            return feats(pixel_values, **k)  # generate()'s own call
        if hasattr(ar, "_hf_hook"):  # offloaded: only forward brings the model to the card
            ar._hf_hook.pre_forward(ar)
        r = feats(pixel_values, grids)
        r.pooler_output = [p.flatten(1).T if p.ndim > 2 else p for p in r.pooler_output]
        return r

    def get_image_tokens(x, grids):
        parts = torch.split(x, grids.prod(-1).tolist())
        ids = ar.model.get_image_tokens([p.T.reshape(-1, int(g[1]), int(g[2])) for p, g in zip(parts, grids)])
        last["codes"] = ids.reshape(-1)
        return last["codes"]

    ar.get_image_features, ar.get_image_tokens = get_image_features, get_image_tokens


def both(**kw):
    """The pipeline's own sampling, after the first greedy tokens."""
    T = kw["input_ids"].shape[1]
    # Codes only: a marker among the image's tokens has no embedding in the transformer.
    kw["suppress_tokens"] = list(range(CODES, ar.config.text_config.vision_vocab_size))
    g = dict(kw, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=min(GREEDY, kw["max_new_tokens"] - 1),
             return_dict_in_generate=True, output_logits=True)
    r = generate(**g)
    last.update(ids=kw["input_ids"][0], greedy=r.sequences[0, T:], logits=torch.cat(r.logits).float()[:, :CODES])
    torch.manual_seed(c.SEED)
    t = time.time()
    s = generate(**kw)
    last["seconds"] = time.time() - t
    print(f"{s.shape[1] - T} image tokens in {last['seconds']:.1f} s", flush=True)
    return s


compat()
ar.generate = both


def codes_f32(prompt, image):
    """The source image's codes with the vision tower and the quantizer in
    F32: in BF16 a quarter of them differ (the nearest code of 16384 moves),
    so Light's F32 tower is held to these."""
    keep = last.get("codes")
    m = ar.model
    m.visual.float()
    m.vqmodel.float()
    try:
        msgs = [[{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]]
        inp = pipe.processor.apply_chat_template(msgs, tokenize=True, target_h=H, target_w=W, return_dict=True, return_tensors="pt")
        grids = inp["image_grid_thw"][:1].to(DEV)
        with torch.no_grad():
            feats = ar.get_image_features(inp["pixel_values"].to(DEV), grids).pooler_output
            out = ar.get_image_tokens(torch.cat(feats, 0), grids).clone()
    finally:
        m.visual.to(torch.bfloat16)
        m.vqmodel.to(torch.bfloat16)
        last["codes"] = keep
    return out


def run(dst, prompt, image=None):
    extra = {}
    with torch.no_grad():
        prior, codes, grids = pipe.generate_prior_tokens(prompt=[prompt], height=H, width=W, image=[[image]] if image else None,
                                                         device=torch.device(DEV))
        pos, neg = pipe.encode_prompt(prompt, True, device=torch.device(DEV), dtype=torch.bfloat16)
    peak = torch.cuda.max_memory_allocated() if DEV == "cuda" else 0
    if image:
        import numpy as np
        extra = dict(img0=torch.from_numpy(np.asarray(image).copy()), codes=last["codes"])
        extra["codes_f32"] = codes_f32(prompt, image)
        print(f"source codes: BF16 and F32 towers agree on {int((extra['codes_f32'].cpu() == extra['codes'].cpu()).sum())} of {extra['codes'].numel()}", flush=True)
    noise = c.noise(1, pipe.transformer.config.in_channels, H // 8, W // 8)
    rec = c.Steps(pipe.scheduler)
    t0 = time.time()
    with torch.no_grad():
        img = pipe(prompt=prompt, image=[image] if image else None, height=H, width=W, num_inference_steps=STEPS, guidance_scale=G,
                   prior_token_ids=prior, prior_token_image_ids=codes, source_image_grid_thw=grids,
                   latents=noise.to(DEV, torch.bfloat16), output_type="pt").images
    c.sync()
    gen_s = time.time() - t0
    rec.restore()
    tokens = prior.view(H // 16, W // 16)[::2, ::2].reshape(-1)
    c.save(dst, dict(extra, noise=noise, ids=last["ids"], tokens=tokens, greedy=last["greedy"], greedy_logits=last["logits"],
                     prompt_embeds=pos[0], negative_embeds=neg[0], image=c.image_pt(img)),
           dict(model="glm_image", repo=repo, prompt=prompt, width=W, height=H, steps=STEPS, guidance=G, seed=c.SEED, load_s=load_s,
                image_tokens_s=last["seconds"], generate_s=gen_s, precision=precision), rec, t0, peak)


run(out_dir, c.PROMPT)
run(os.path.join(out_dir, "edit"), EDIT, Image.open(os.path.join(out_dir, "ref.png")).convert("RGB"))

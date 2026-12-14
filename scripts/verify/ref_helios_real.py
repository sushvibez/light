#!/usr/bin/env python3
"""Helios real-weight reference (diffusers >= 0.37) for
diffusion/helios_real_test.go.

    python -I scripts/verify/ref_helios_real.py <out> [BestWishYsh/Helios-Distilled]
        [--image FILE | --video FILE] [--frames 66] [--steps 20,20,20] [--no-f32] [--offload]

Runs the model's own settings (Base 50 steps at guidance 5, Mid 3 x 20 at 5,
Distilled 3 x 2 without guidance) at 640 x 384 with the transformer in BF16 and
the text encoder and VAE in F32, and records into <out>/helios.ref.safetensors:
the prompt's ids and states, the random numbers drawn, the latents after every
step, one transformer call in the first and in the second chunk (its inputs,
the BF16 output and, unless --no-f32, the F32 output), the final latents; the
clip as frames.npy and helios_diffusers.mp4. settings in <out>/helios.ref.json.

Weights per model: 57.2 GB transformer (F32), 22.7 GB text encoder, 0.5 GB VAE.
GPU memory: 80 GB with the F32 call; 40 GB with --no-f32, 16 GB with --no-f32
--offload. Host memory: 64 GB or more.
"""
import argparse, gc, json, os

import numpy as np
import torch
from diffusers import AutoencoderKLWan, HeliosPipeline, HeliosPyramidPipeline, HeliosTransformer3DModel
from diffusers.utils import export_to_video, load_image, load_video
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoTokenizer, UMT5EncoderModel

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("repo", nargs="?", default="BestWishYsh/Helios-Distilled")
ap.add_argument("--image")
ap.add_argument("--video")
ap.add_argument("--frames", type=int, default=66)
ap.add_argument("--steps", default="")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=384)
ap.add_argument("--no-f32", action="store_true")
ap.add_argument("--offload", action="store_true")
ap.add_argument("--prompt", default="A vibrant tropical fish swimming gracefully among colorful coral reefs in a clear, "
                "turquoise ocean. The fish has bright blue and yellow scales with a small, distinctive orange spot on its "
                "side, its fins moving fluidly. A close-up shot with dynamic movement.")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"  # the CPU is for a try on tiny weights
os.makedirs(a.out, exist_ok=True)
# Not transformer_init / transformer_ode, the training stages' weights (57 GB each).
repo = a.repo if os.path.isdir(a.repo) else snapshot_download(
    a.repo, allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*", "transformer/*", "vae/*"])
idx = json.load(open(os.path.join(repo, "model_index.json")))
pyramid, distilled = idx["_class_name"] == "HeliosPyramidPipeline", idx.get("is_distilled", False)
negative = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
            "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
            "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
            "background, three legs, many people in the background, walking backwards")
steps = [int(v) for v in a.steps.split(",")] if a.steps else [2] * 3 if distilled else [20] * 3 if pyramid else [50]
guidance = 1.0 if distilled else 5.0
L, ref = 512, {}

# The prompt, on the CPU in F32.
tok = AutoTokenizer.from_pretrained(os.path.join(repo, "tokenizer"))
te = UMT5EncoderModel.from_pretrained(os.path.join(repo, "text_encoder"), torch_dtype=torch.float32).eval()


def encode(text):
    ids = tok([text], max_length=L, truncation=True, add_special_tokens=True, return_tensors="pt").input_ids
    with torch.no_grad():
        e = te(ids).last_hidden_state
    return ids, torch.cat([e, e.new_zeros(1, L - e.shape[1], e.shape[2])], 1)


ref["ids"], ref["embeds"] = encode(a.prompt)
ref["neg_ids"], ref["neg_embeds"] = encode(negative)
del te
gc.collect()

tr = HeliosTransformer3DModel.from_pretrained(os.path.join(repo, "transformer"), torch_dtype=torch.bfloat16).eval()
vae = AutoencoderKLWan.from_pretrained(os.path.join(repo, "vae"), torch_dtype=torch.float32).eval()
cls = HeliosPyramidPipeline if pyramid else HeliosPipeline
pipe = cls.from_pretrained(repo, transformer=tr, vae=vae, text_encoder=None, tokenizer=None)
if a.offload:
    from diffusers.hooks import apply_group_offloading
    apply_group_offloading(tr, onload_device=torch.device(dev), offload_type="block_level", num_blocks_per_group=1,
                           use_stream=True)
    vae.to(dev)
else:
    pipe.to(dev)

draws = {"normal": [], "uniform": []}
randn, rand = torch.randn, torch.rand


def recorded(kind, f):
    def g(*x, **k):
        t = f(*x, **k)
        draws[kind].append(t.detach().flatten().float().cpu())
        return t
    return g


calls, per_chunk = [], sum(steps) * (2 if distilled else 1)
passes = 2 if guidance > 1 else 1
want = {min(2, per_chunk - 1) * passes: "call1", (per_chunk + min(1, sum(steps) - 1)) * passes: "call2"}
n, real = [0], tr.forward


def forward(*x, **k):
    y = real(*x, **k)
    name = want.get(n[0])
    if name:
        kept = {q: v.detach().cpu() for q, v in k.items() if torch.is_tensor(v)}
        kept["bf16"] = y[0].detach().float().cpu()
        calls.append((name, kept))
    n[0] += 1
    return y


tr.forward = forward
lat = []


def seen(p, i, t, c):
    lat.append(c["latents"].detach().float().flatten().cpu())
    return c


kw = dict(pyramid_num_inference_steps_list=steps) if pyramid else dict(num_inference_steps=steps[0])
if distilled:
    kw["is_amplify_first_chunk"] = True
if a.image:
    kw["image"] = load_image(a.image).resize((a.width, a.height))
if a.video:
    kw["video"] = load_video(a.video)
torch.randn, torch.rand = recorded("normal", randn), recorded("uniform", rand)
try:
    with torch.no_grad():
        vid = pipe(prompt_embeds=ref["embeds"].to(dev), negative_prompt_embeds=ref["neg_embeds"].to(dev), height=a.height,
                   width=a.width, num_frames=a.frames, guidance_scale=guidance, generator=torch.Generator(dev).manual_seed(42),
                   callback_on_step_end=seen, output_type="np", **kw).frames[0]
finally:
    torch.randn, torch.rand = randn, rand
if dev == "cuda":
    print("peak GPU memory, GB:", torch.cuda.max_memory_allocated() / 1e9)
try:
    export_to_video(list(vid), os.path.join(a.out, "helios_diffusers.mp4"), fps=24)
except ImportError as e:  # needs opencv-python or imageio-ffmpeg; frames.npy has the same frames
    print("no helios_diffusers.mp4:", str(e).strip())
np.save(os.path.join(a.out, "frames.npy"), vid.astype(np.float32))
for k, v in draws.items():
    if v:
        ref[k] = torch.cat(v)
ref["steps"] = torch.cat(lat)

f32 = None
if not a.no_f32:
    del pipe, tr, real
    gc.collect()
    torch.cuda.empty_cache()
    f32 = HeliosTransformer3DModel.from_pretrained(os.path.join(repo, "transformer"), torch_dtype=torch.float32).eval().to(dev)
for name, k in calls:
    bf = k.pop("bf16")
    if f32 is not None:
        with torch.no_grad():
            y = f32(**{q: v.to(dev, torch.float32 if v.is_floating_point() and q != "timestep" else None) for q, v in k.items()},
                    return_dict=False)[0]
        ref[name + "_f32"] = y.float().cpu()
        print(name, "BF16 vs F32, relative RMS:", ((bf - ref[name + "_f32"]).pow(2).mean() / ref[name + "_f32"].pow(2).mean()).sqrt().item())
    ref[name + "_bf16"], ref[name + "_x"] = bf, k["hidden_states"].float()
    ref[name + "_t"] = k["timestep"].float()
    for w in ("short", "mid", "long"):
        ref[name + "_" + w] = k["latents_history_" + w].float()
save_file({k: v.contiguous().clone() for k, v in ref.items()}, os.path.join(a.out, "helios.ref.safetensors"))
json.dump({"pipe": repo, "prompt": a.prompt, "negative": negative, "frames": a.frames, "out_frames": len(vid), "steps": steps, "width": a.width, "height": a.height,
           "guidance": guidance, "image": a.image or "", "video": a.video or ""}, open(os.path.join(a.out, "helios.ref.json"), "w"))

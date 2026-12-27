"""CogVideoX-5B and -2B (zai-org/CogVideoX-5b, zai-org/CogVideoX-2b) on real
weights with diffusers' CogVideoXPipeline, for diffusion/cogvideox_real_test.go.

usage: ref_cogvideox_real.py <CogVideoX-5b, -2b or 1.5-5B folder> <out dir> [steps [WxHxframes [tiled]]]

Text to video at 720x480, 49 frames (or the size given), guidance 6 with dynamic CFG, the
release's DDIM scheduler, seed 42, in the 16-bit type the transformer's
weights are stored in, as the release runs it (BF16 for the 5B, FP16 for the
2B; the keys and files named bf16 hold that run) (the 5B
does not fit a teacher-forced F32 loop in memory and time; F32 runs of T5,
one transformer call and the VAE decode give the precision bars). With
"tiled" both VAE decodes run with enable_tiling()'s defaults (CogVideoX 1.5
at 1360x768: the whole decode does not fit in 48 GB). Writes to
<out>: cog.ref.safetensors, cog.ref.json, frames_bf16.npy and
frames_f32.npy ((1, 3, F, H, W) in [0, 1]) and cog_ref.mp4:

  ids, neg_ids          the prompt's and the empty negative's T5 ids
  pos_bf16, neg_bf16    the T5 states in 16 bits, as run
  pos_f32               the prompt's states with T5 at F32
  noise                 the initial latents (1, 13, 16, 60, 90), rounded to 16 bits
  x_<i>                 the latents going into step i (every step)
  cond_<i>, uncond_<i>  the transformer's predictions at steps in TF_STEPS
  cond32_<i>            the conditional prediction with the transformer at F32
  latents               the final latents (before 1 / scaling_factor)
"""
import gc
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file

from diffusers import AutoencoderKLCogVideoX, CogVideoXPipeline, CogVideoXTransformer3DModel
from diffusers.utils import export_to_video
from transformers import T5EncoderModel

repo, out = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 50
# optional: <width>x<height>x<frames> (CogVideoX 1.5: its training size, fewer frames for a cheaper check)
size = [int(v) for v in sys.argv[4].split("x")] if len(sys.argv) > 4 else [720, 480, 49]
tiled = len(sys.argv) > 5 and sys.argv[5] == "tiled"
os.makedirs(out, exist_ok=True)
dev = "cuda"


def stored16(folder):
    """The 16-bit type a folder's safetensors store their weights in."""
    for name in sorted(os.listdir(folder)):
        if name.endswith(".safetensors"):
            with open(os.path.join(folder, name), "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                head = json.loads(fh.read(n))
            if any(isinstance(v, dict) and v.get("dtype") == "F16" for v in head.values()):
                return torch.float16
    return torch.bfloat16


bf = stored16(os.path.join(repo, "transformer"))
print("16-bit type:", bf, flush=True)
prompt = ("A panda, dressed in a small red jacket and a tiny hat, sits on a wooden stool in a serene bamboo forest, "
          "strumming a small acoustic guitar while sunlight filters through the tall bamboo.")
(W, H, frames), g, seed = size, 6.0, 42
TF_STEPS = [0, steps // 2, steps - 1]
ref, timing = {}, {}


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def free():
    gc.collect()
    torch.cuda.empty_cache()


pipe = CogVideoXPipeline.from_pretrained(repo, torch_dtype=bf)
if tiled:
    pipe.vae.enable_tiling()
tok = pipe.tokenizer
enc_ids = lambda s: tok(s, padding="max_length", max_length=226, truncation=True, add_special_tokens=True,
                        return_tensors="pt").input_ids
ref["ids"], ref["neg_ids"] = enc_ids(prompt)[0], enc_ids("")[0]

# T5 at F32 for the bar, then the pipeline's own 16-bit encode.
with torch.no_grad():
    t5 = T5EncoderModel.from_pretrained(os.path.join(repo, "text_encoder"), torch_dtype=torch.float32).to(dev).eval()
    pos32 = t5(ref["ids"][None].to(dev))[0]
    del t5
    free()
    pipe.text_encoder.to(dev)
    pos, neg = pipe.encode_prompt(prompt, "", do_classifier_free_guidance=True, num_videos_per_prompt=1,
                                  max_sequence_length=226, device=dev, dtype=bf)
pipe.text_encoder.to("cpu")
pipe.text_encoder = None
free()
ref["pos_f32"], ref["pos_bf16"], ref["neg_bf16"] = pos32.float().cpu(), pos.float().cpu(), neg.float().cpu()
print(f"T5: {pos.shape[1]} tokens, 16-bit states {rel(pos, pos32):.4g} from F32", flush=True)

pipe.transformer.to(dev)
pipe.vae.to(dev)
F, h, w = (frames - 1) // 4 + 1, H // 8, W // 8
# CogVideoX 1.5: the pipeline pads the latent frames at the front to whole temporal patches and drops them
# before the decode.
pt = pipe.transformer.config.patch_size_t or 1
extra = (pt - F % pt) % pt
F += extra
fps = 16 if pt > 1 else 8
noise = torch.randn((1, F, 16, h, w), generator=torch.Generator("cpu").manual_seed(seed)).to(bf)
ref["noise"] = noise.float()

calls = []
orig_forward = pipe.transformer.forward


def recording_forward(*a, **k):
    o = orig_forward(*a, **k)
    calls.append((k["hidden_states"], k["timestep"], o[0] if isinstance(o, tuple) else o.sample))
    return o


pipe.transformer.forward = recording_forward
t0 = time.time()
with torch.no_grad():
    lat = pipe(prompt_embeds=pos, negative_prompt_embeds=neg, height=H, width=W, num_frames=frames,
               num_inference_steps=steps, guidance_scale=g, use_dynamic_cfg=True, latents=noise.to(dev),
               output_type="latent", return_dict=False)[0]
torch.cuda.synchronize()
timing["loop_s"] = time.time() - t0
pipe.transformer.forward = orig_forward
ts = [int(c[1][0]) for c in calls]
assert len(calls) == steps, f"{len(calls)} transformer calls for {steps} steps"
for i, (x, t, o) in enumerate(calls):
    ref[f"x_{i}"] = x[:1].float().cpu()  # the batch is [uncond, cond] with the same latents
    if i in TF_STEPS:
        ref[f"uncond_{i}"], ref[f"cond_{i}"] = o[0:1].float().cpu(), o[1:2].float().cpu()
ref["latents"] = lat.float().cpu()
del calls
print(f"{steps} steps in {timing['loop_s']:.0f} s, timesteps {ts[:3]}...{ts[-1]}", flush=True)

pipe.transformer.to("cpu")  # room for the decode (CogVideoX 1.5's frames are large)
free()
# The release's 16-bit decode.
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

# The transformer at F32 on the run's own inputs at the teacher-forced steps.
with torch.no_grad():
    tr32 = CogVideoXTransformer3DModel.from_pretrained(os.path.join(repo, "transformer"),
                                                       torch_dtype=torch.float32).to(dev).eval()
    pipe.transformer = tr32
    rope = (pipe._prepare_rotary_positional_embeddings(H, W, F, torch.device(dev))
            if tr32.config.use_rotary_positional_embeddings else None)
    pipe.transformer = None
    for i in TF_STEPS:
        y = tr32(hidden_states=ref[f"x_{i}"].to(dev), encoder_hidden_states=ref["pos_bf16"].to(dev),
                 timestep=torch.tensor([ts[i]], device=dev), image_rotary_emb=rope, return_dict=False)[0]
        ref[f"cond32_{i}"] = y.float().cpu()
        print(f"step {i}: 16-bit cond prediction {rel(ref[f'cond_{i}'], y.cpu()):.4g} from F32", flush=True)
    del tr32, y
free()

# The VAE at F32 on the run's final latents.
pipe.vae.to(torch.float32)
try:
    t0 = time.time()
    with torch.no_grad():
        vid = pipe.decode_latents(lat[:, extra:].float())
    timing["decode_f32_s"] = time.time() - t0
    v32 = ((vid.float() + 1) / 2).clamp(0, 1).cpu()
    np.save(os.path.join(out, "frames_f32.npy"), v32.numpy().astype(np.float32))
    print(f"VAE: 16-bit frames {float((v16 - v32).abs().mean()):.4g} from F32 on average", flush=True)
except torch.OutOfMemoryError as e:
    print("F32 decode did not fit:", e)

save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "cog.ref.safetensors"))
with open(os.path.join(out, "cog.ref.json"), "w") as f:
    json.dump({"pipe": repo, "prompt": prompt, "width": W, "height": H, "frames": frames, "steps": steps,
               "guidance": g, "seed": seed, "fps": fps, "timesteps": ts, "tf_steps": TF_STEPS,
               "scaling_factor": pipe.vae.config.scaling_factor, "dtype": str(bf).replace("torch.", ""),
               "vae_tiling": tiled, "timing": timing}, f, indent=1)
print("done", tuple(v16.shape), timing)

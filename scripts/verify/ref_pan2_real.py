"""PAN 2 (IFM/PAN2) on real weights with the release's own diffusers code,
for diffusion/pan2_real_test.go.

usage: ref_pan2_real.py <IFM/PAN2 folder> <out dir> [steps] [first frame]

Needs diffusers with PAN 2 (its main branch). Text to video at 832x480,
33 frames, guidance 2.5, seed 0; with a first frame, image to video (the
release's resize and centre crop, VAE mode, the given frame taking the
conditional prediction) and also cond (1, 49, 9, 30, 52). Writes <out>/pan2.ref.safetensors,
pan2.ref.json, frames.npy (F, H, W, 3) in [0, 1] and pan2_ref.mp4:

  ids, neg_ids         the prompt's and default negative's token ids
  pos_bf16, neg_bf16   the text states (hidden_states[-3]) at BF16, as run
  pos_f32              the prompt's states with the encoder at F32
  noise                the seeded initial latents (1, 48, 9, 30, 52)
  call1_t, call1_bf16  one conditional transformer call at the first step
  latents              the denoised latents after the whole run
"""
import gc
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
from diffusers.models.transformers.transformer_pan2 import PAN2Transformer3DModel
from diffusers.modular_pipelines.pan2.encoders import get_pan2_default_negative_prompt, get_pan2_prompt_embeds
from diffusers.utils import export_to_video
from transformers import AutoTokenizer, Qwen3_5TextModel

repo, out = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
image_path = sys.argv[4] if len(sys.argv) > 4 else ""
os.makedirs(out, exist_ok=True)
dev = "cuda"
prompt = "A red fox trots through fresh snow in a pine forest at dawn."
if image_path:
    prompt = "The astronaut slowly turns toward the camera and waves, dust drifting around the boots."
W, H, frames, fps, g, seed = 832, 480, 33, 24.0, 2.5, 0
system = "You are a helpful assistant. Generate the video with the following instructions."
skip, max_len = 2, 1536

with open(os.path.join(repo, "modular_model_index.json")) as f:
    idx = json.load(f)
for k in ("system_message", "num_hidden_layers_to_skip"):
    if k in idx:
        print(k, "from the index:", repr(idx[k])[:120])
system = idx.get("system_message", system)
skip = idx.get("num_hidden_layers_to_skip", skip)

tok = AutoTokenizer.from_pretrained(os.path.join(repo, "tokenizer"))
negative = get_pan2_default_negative_prompt(frames, fps)


def ids_of(text):
    header = tok("<|im_start|>user\n", add_special_tokens=False).input_ids
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": text or " "}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True).input_ids
    crop = next(i + len(header) for i in range(len(ids)) if ids[i : i + len(header)] == header)
    return ids[: crop + max_len], crop


ref = {}
(ids, crop), (nids, ncrop) = ids_of(prompt), ids_of(negative)
ref["ids"], ref["neg_ids"] = torch.tensor(ids), torch.tensor(nids)


@torch.no_grad()
def encode(dtype):
    enc = Qwen3_5TextModel.from_pretrained(os.path.join(repo, "text_encoder"), torch_dtype=dtype).to(dev).eval()
    e = lambda s: get_pan2_prompt_embeds(enc, tok, s, system, skip, max_len, dev)
    r = e(prompt), (e(negative) if dtype == torch.bfloat16 else None)
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    return r


pos32, _ = encode(torch.float32)
pos, neg = encode(torch.bfloat16)
ref["pos_f32"] = pos32.float().cpu()
ref["pos_bf16"], ref["neg_bf16"] = pos.float().cpu(), neg.float().cpu()
d = (pos.float() - pos32.float()).norm() / pos32.float().norm()
print(f"prompt states: {pos.shape[1]} tokens (crop {crop}), BF16 {d:.4g} from F32; negative {neg.shape[1]} tokens")

tr = PAN2Transformer3DModel.from_pretrained(os.path.join(repo, "transformer"), torch_dtype=torch.bfloat16).to(dev).eval()
dt = tr.dtype
sched = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(repo, "scheduler"))
sched.set_timesteps(sigmas=np.linspace(1.0, 0.0, steps + 1)[:-1], device=dev)
F, h, w = (frames - 1) // 4 + 1, H // 16, W // 16
gen = torch.Generator("cpu").manual_seed(seed)
lat = torch.randn((1, 48, F, h, w), generator=gen, dtype=torch.float32).to(dev)
ref["noise"] = lat.cpu()
cond = torch.zeros((1, 49, F, h, w), device=dev)
n_cond = 0
if image_path:
    from PIL import Image
    from diffusers.modular_pipelines.pan2.encoders import resize_and_center_crop
    from diffusers.video_processor import VideoProcessor
    vae = AutoencoderKLWan.from_pretrained(os.path.join(repo, "vae"), torch_dtype=torch.bfloat16).to(dev).eval()
    img = resize_and_center_crop(Image.open(image_path).convert("RGB"), H, W)
    x = VideoProcessor(vae_scale_factor=16).preprocess(img, height=H, width=W).unsqueeze(2).to(dev, vae.dtype)
    with torch.no_grad():
        il = vae.encode(x).latent_dist.mode()
    m = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(il)
    s = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(il)
    il = ((il - m) / s).float()
    cond[:, :48, :1], cond[:, 48:, :1], n_cond = il, 1.0, il.shape[2]
    ref["cond"] = cond.cpu()
    del vae
    torch.cuda.empty_cache()

with torch.no_grad():
    for i, t in enumerate(sched.timesteps):
        x = torch.cat([lat.to(dt), cond.to(dt)], dim=1)
        ts = t.expand(1)
        vp = tr(hidden_states=x, timestep=ts, encoder_hidden_states=pos.to(dt), return_dict=False)[0]
        vn = tr(hidden_states=x, timestep=ts, encoder_hidden_states=neg.to(dt), return_dict=False)[0]
        if i == 0:
            ref["call1_t"], ref["call1_bf16"] = t.float().reshape(1).cpu(), vp.float().cpu()
        v = vn + g * (vp - vn)
        v[:, :, :n_cond] = vp[:, :, :n_cond]
        lat = sched.step(v, t, lat, return_dict=False)[0]
        print(f"step {i + 1}/{steps}", flush=True)
ref["latents"] = lat.float().cpu()
del tr
gc.collect()
torch.cuda.empty_cache()

vae = AutoencoderKLWan.from_pretrained(os.path.join(repo, "vae"), torch_dtype=torch.bfloat16).to(dev).eval()
m = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(lat)
s = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(lat)
with torch.no_grad():
    vid = vae.decode((lat * s + m).to(vae.dtype), return_dict=False)[0]
vid = ((vid.float() + 1) / 2).clamp(0, 1)[0].permute(1, 2, 3, 0).cpu().numpy()  # (F, H, W, 3)
np.save(os.path.join(out, "frames.npy"), vid.astype(np.float32))
export_to_video(list(vid), os.path.join(out, "pan2_ref.mp4"), fps=int(fps))

save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "pan2.ref.safetensors"))
with open(os.path.join(out, "pan2.ref.json"), "w") as f:
    json.dump({"pipe": repo, "prompt": prompt, "negative": negative, "width": W, "height": H, "frames": frames,
               "fps": fps, "steps": steps, "guidance": g, "image": image_path, "crop": crop, "neg_crop": ncrop}, f)
print("done", vid.shape)

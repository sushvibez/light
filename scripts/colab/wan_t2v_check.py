#!/usr/bin/env python3
"""Wan2.1-T2V-1.3B real-weight references (Colab GPU, F32) for
diffusion/wan_real_test.go.

    python scripts/colab/wan_t2v_check.py <out_dir>

Downloads Wan-AI/Wan2.1-T2V-1.3B-Diffusers (~17 GB: UMT5-XXL 11 GB, DiT
5.7 GB, VAE 0.5 GB) to <out_dir>/pipe and runs diffusers' WanPipeline at
F32 (the text encoder on the GPU when it has >= 30 GB, else on the CPU):

  1. the prompt and negative prompt token ids and their UMT5 embeddings
     (512 tokens, zero-padded as the pipeline pads them);
  2. one transformer forward on fixed latents (1, 16, 5, 30, 52) at the
     schedule's first timestep;
  3. text-to-video: WAN_FRAMES (17) frames at WAN_HEIGHT x WAN_WIDTH
     (480 x 832), WAN_STEPS (20) steps, guidance 5, from saved noise: the
     denoised latents and the decoded video in [0, 1].

<out_dir>/wan21.ref.safetensors holds the tensors, wan21.ref.json the
settings, wan21_ref.mp4 the clip. Then, with Light on the same machine:

    LIGHT_WAN_REF=<out_dir> go test ./diffusion -run TestWanRealMatchesDiffusers -v -timeout 2h
"""
import json, os, sys, time

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from diffusers import WanPipeline
from diffusers.utils import export_to_video

REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
# True F32: PyTorch lets cuDNN convolutions use TF32 by default (10-bit
# mantissa inputs), which moves the VAE's moments by ~3e-2.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
F = int(os.environ.get("WAN_FRAMES", 17))
H = int(os.environ.get("WAN_HEIGHT", 480))
W = int(os.environ.get("WAN_WIDTH", 832))
STEPS = int(os.environ.get("WAN_STEPS", 20))
G = 5.0
PROMPT = "A red fox trotting through fresh snow in a birch forest at sunrise, cinematic, shallow depth of field"
NEG = "blurry, low quality, distorted"

local = snapshot_download(REPO, local_dir=os.path.join(out, "pipe"))
pipe = WanPipeline.from_pretrained(local, torch_dtype=torch.float32)
big = dev == "cuda" and torch.cuda.get_device_properties(0).total_memory >= 30e9
te_dev = dev if big else "cpu"
pipe.text_encoder.to(te_dev)

L = 512


def encode(text):
    tok = pipe.tokenizer([text], padding="max_length", max_length=L, truncation=True, add_special_tokens=True,
                         return_attention_mask=True, return_tensors="pt")
    n = int(tok.attention_mask.sum())
    with torch.no_grad():
        h = pipe.text_encoder(tok.input_ids.to(te_dev), tok.attention_mask.to(te_dev)).last_hidden_state.float().cpu()
    h = torch.cat([h[:, :n], h.new_zeros(1, L - n, h.shape[2])], 1)
    return tok.input_ids[0, :n].clone(), h


t0 = time.time()
ids, emb = encode(PROMPT)
neg_ids, neg_emb = encode(NEG)
t_enc = time.time() - t0
print(f"text: {len(ids)} / {len(neg_ids)} tokens, encode {t_enc:.1f}s on {te_dev}")
pipe.text_encoder.to("cpu")
torch.cuda.empty_cache() if dev == "cuda" else None
pipe.transformer.to(dev)
pipe.vae.to(dev)

# 2. One transformer forward.
pipe.scheduler.set_timesteps(STEPS)
t_first = pipe.scheduler.timesteps[0]
g = torch.Generator().manual_seed(1)
fwd_x = torch.randn(1, 16, 5, 30, 52, generator=g)
with torch.no_grad():
    t0 = time.time()
    fwd = pipe.transformer(hidden_states=fwd_x.to(dev), timestep=t_first.view(1).to(dev),
                           encoder_hidden_states=emb.to(dev), return_dict=False)[0].float().cpu()
t_fwd = time.time() - t0
print(f"forward {tuple(fwd.shape)} at t={int(t_first)}: {t_fwd:.1f}s, |v| max {fwd.abs().max():.3f}")

# 3. Text-to-video from saved noise.
init = torch.randn(1, 16, (F - 1) // 4 + 1, H // 8, W // 8, generator=g)
kw = dict(prompt_embeds=emb.to(dev), negative_prompt_embeds=neg_emb.to(dev), height=H, width=W, num_frames=F,
          num_inference_steps=STEPS, guidance_scale=G, max_sequence_length=L)
step_at = []


def on_step(pipe_, i, t, cb):
    torch.cuda.synchronize() if dev == "cuda" else None
    step_at.append(time.time())
    return cb


with torch.no_grad():
    t0 = time.time()
    lat = pipe(latents=init.clone().to(dev), output_type="latent", callback_on_step_end=on_step,
               **kw).frames.float().cpu()
    t1 = time.time()
    z = lat.to(dev)
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    std = torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    vid = pipe.vae.decode(z * std + mean, return_dict=False)[0]
    vid = (vid / 2 + 0.5).clamp(0, 1).float().cpu()  # (1, 3, F, H, W)
t2 = time.time()
per = (step_at[-1] - step_at[0]) / (len(step_at) - 1)
print(f"t2v: {STEPS} steps {t1 - t0:.1f}s (first {step_at[0] - t0:.2f}s, then {per:.2f}s / step), "
      f"decode {t2 - t1:.1f}s, video {tuple(vid.shape)}")
export_to_video(list(vid[0].permute(1, 2, 3, 0).numpy()), os.path.join(out, "wan21_ref.mp4"), fps=16)

save_file({"ids": ids.long(), "neg_ids": neg_ids.long(), "embeds": emb.contiguous(), "neg_embeds": neg_emb.contiguous(),
           "fwd_latents": fwd_x.contiguous(), "fwd_out": fwd.contiguous(), "init": init.contiguous(),
           "latents": lat.contiguous(), "video": vid.contiguous()}, os.path.join(out, "wan21.ref.safetensors"))
json.dump({"repo": REPO, "prompt": PROMPT, "negative_prompt": NEG, "frames": F, "height": H, "width": W,
           "steps": STEPS, "guidance": G, "fwd_timestep": int(t_first), "max_sequence_length": L,
           "text_encoder_device": te_dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
           "seconds": {"encode": t_enc, "forward": t_fwd, "first_step": step_at[0] - t0, "per_step": per,
                       "decode": t2 - t1}}, open(os.path.join(out, "wan21.ref.json"), "w"), indent=1)

#!/usr/bin/env python3
"""Wan2.2-TI2V-5B real-weight references (Colab GPU) for
diffusion/wan22_real_test.go.

    python scripts/colab/wan22_check.py <out_dir>

Downloads Wan-AI/Wan2.2-TI2V-5B-Diffusers (~34 GB: UMT5-XXL 11 GB, DiT
20 GB at F32, VAE 2.8 GB) to <out_dir>/pipe and runs diffusers with TF32
off (true F32; the text encoder at F32 on the CPU). Sized for an L4
(23 GB): the 20 GB F32 DiT runs only the forwards, the pipelines run the
DiT in BF16 (as diffusers does on such a GPU) with the VAE at F32.

  1. the prompt and negative prompt token ids and their UMT5 embeddings
     (512 tokens, zero-padded as the pipeline pads them);
  2. transformer forwards on fixed latents (1, 48, 5, H/16, W/16) at the
     schedule's first timestep, F32 and BF16 (fwd_out[_bf16]): one
     timestep for all tokens, and per-token timesteps that are 0 on the
     first latent frame (fwd_i2v_out[_bf16], what image-to-video passes);
  3. text-to-video (WanPipeline, expand_timesteps, BF16 DiT): WAN_FRAMES
     (17) frames at WAN_HEIGHT x WAN_WIDTH (704 x 1280), WAN_STEPS (20)
     steps, guidance 5, from saved noise: the latents and the video;
  4. image-to-video (WanImageToVideoPipeline on the same components) from
     the text-to-video clip's first frame (saved as wan22_image.png at the
     output size, so no resize), other saved noise: the image's normalised
     latent (F32 VAE), the latents and the video.

<out_dir>/wan22.ref.safetensors holds the tensors, wan22.ref.json the
settings and timings. Then, with Light on the same machine:

    LIGHT_WAN22_REF=<out_dir> go test ./diffusion -run TestWan22RealMatchesDiffusers -v -timeout 3h
"""
import json, os, sys, time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import save_file
from diffusers import WanImageToVideoPipeline, WanPipeline, WanTransformer3DModel

REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
dev = "cuda"
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
tag = "wan22"
F = int(os.environ.get("WAN_FRAMES", 17))
H = int(os.environ.get("WAN_HEIGHT", 704))
W = int(os.environ.get("WAN_WIDTH", 1280))
STEPS = int(os.environ.get("WAN_STEPS", 20))
G = 5.0
PROMPT = "A red fox trotting through fresh snow in a birch forest at sunrise, cinematic, shallow depth of field"
NEG = "blurry, low quality, distorted"
L = 512

local = snapshot_download(REPO, local_dir=os.path.join(out, "pipe"))
pipe = WanPipeline.from_pretrained(local, torch_dtype=torch.float32)
assert pipe.config.expand_timesteps
pipe.text_encoder.to("cpu")


def encode(text):
    tok = pipe.tokenizer([text], padding="max_length", max_length=L, truncation=True, add_special_tokens=True,
                         return_attention_mask=True, return_tensors="pt")
    n = int(tok.attention_mask.sum())
    with torch.no_grad():
        h = pipe.text_encoder(tok.input_ids, tok.attention_mask).last_hidden_state.float()
    h = torch.cat([h[:, :n], h.new_zeros(1, L - n, h.shape[2])], 1)
    return tok.input_ids[0, :n].clone(), h


t0 = time.time()
ids, emb = encode(PROMPT)
neg_ids, neg_emb = encode(NEG)
t_enc = time.time() - t0
print(f"text: {len(ids)} / {len(neg_ids)} tokens, encode {t_enc:.1f}s on the CPU", flush=True)
pipe.transformer.to(dev)
refs = {"ids": ids.long(), "neg_ids": neg_ids.long(), "embeds": emb.contiguous(), "neg_embeds": neg_emb.contiguous()}
secs = {"encode": t_enc}

# 2. Transformer forwards.
pipe.scheduler.set_timesteps(STEPS)
t_first = pipe.scheduler.timesteps[0]
g = torch.Generator().manual_seed(1)
h, w = H // 16, W // 16
fwd_x = torch.randn(1, 48, 5, h, w, generator=g)
mask = torch.ones(5, h // 2, w // 2)
mask[0] = 0
refs["fwd_latents"] = fwd_x
for dt, sfx in ((torch.float32, ""), (torch.bfloat16, "_bf16")):
    if dt == torch.bfloat16:
        # Reload at BF16 as diffusers' BF16 run loads it (time embedder,
        # scale_shift_tables and norms stay F32: _keep_in_fp32_modules).
        pipe.register_modules(transformer=None)
        torch.cuda.empty_cache()
        pipe.register_modules(transformer=WanTransformer3DModel.from_pretrained(
            local, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev))
    with torch.no_grad():
        t0 = time.time()
        fwd = pipe.transformer(hidden_states=fwd_x.to(dev, dt), timestep=t_first.view(1).to(dev),
                               encoder_hidden_states=emb.to(dev, dt), return_dict=False)[0].float().cpu()
        torch.cuda.synchronize()
        secs["forward" + sfx] = time.time() - t0
        ts = (mask * t_first).flatten().unsqueeze(0).to(dev)
        fwd2 = pipe.transformer(hidden_states=fwd_x.to(dev, dt), timestep=ts, encoder_hidden_states=emb.to(dev, dt),
                                return_dict=False)[0].float().cpu()
    print(f"forward{sfx} {tuple(fwd.shape)} at t={int(t_first)}: {secs['forward' + sfx]:.1f}s", flush=True)
    refs["fwd_out" + sfx], refs["fwd_i2v_out" + sfx] = fwd, fwd2
dt = torch.bfloat16
pipe.vae.to(dev)

kw = dict(prompt_embeds=emb.to(dev, dt), negative_prompt_embeds=neg_emb.to(dev, dt), height=H, width=W,
          num_frames=F, num_inference_steps=STEPS, guidance_scale=G, max_sequence_length=L)
mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
std = torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)


def run(p, name, init, **extra):
    step_at = []

    def on_step(pipe_, i, t, cb):
        torch.cuda.synchronize()
        step_at.append(time.time())
        return cb

    with torch.no_grad():
        t0 = time.time()
        lat = p(latents=init.clone().to(dev), output_type="latent", callback_on_step_end=on_step, **kw,
                **extra).frames.float()
        t1 = time.time()
        pipe.transformer.to("cpu")  # the 720p decode needs the room
        torch.cuda.empty_cache()
        t1b = time.time()
        vid = pipe.vae.decode(lat * std + mean, return_dict=False)[0]
        vid = (vid / 2 + 0.5).clamp(0, 1).float().cpu()
        torch.cuda.synchronize()
    t2 = time.time()
    pipe.transformer.to(dev)
    per = (step_at[-1] - step_at[0]) / (len(step_at) - 1)
    print(f"{name}: {STEPS} steps {t1 - t0:.1f}s ({per:.2f}s / step after the first), decode {t2 - t1b:.1f}s, "
          f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    secs[name] = {"steps": t1 - t0, "per_step": per, "decode": t2 - t1b}
    refs[name + "_init"] = init
    refs[name + "_latents"] = lat.cpu()
    refs[name + "_video"] = vid
    return vid


# 3. Text-to-video.
vid = run(pipe, "t2v", torch.randn(1, 48, (F - 1) // 4 + 1, h, w, generator=g))

# 4. Image-to-video from the clip's first frame.
img_path = os.path.join(out, "wan22_image.png")
if True:
    fr = (vid[0, :, 0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(fr).save(img_path)
img = Image.open(img_path).convert("RGB")
i2v = WanImageToVideoPipeline(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder, vae=pipe.vae,
                              scheduler=pipe.scheduler, transformer=pipe.transformer, expand_timesteps=True)
with torch.no_grad():
    px = i2v.video_processor.preprocess(img, height=H, width=W).to(dev).unsqueeze(2)
    cond = pipe.vae.encode(px).latent_dist.mode()
    refs["i2v_cond"] = ((cond - mean) * (1.0 / std)).float().cpu()
g2 = torch.Generator().manual_seed(2)
run(i2v, "i2v", torch.randn(1, 48, (F - 1) // 4 + 1, h, w, generator=g2), image=img)

for k in refs:
    refs[k] = refs[k].contiguous()
save_file(refs, os.path.join(out, tag + ".ref.safetensors"))
json.dump({"repo": REPO, "prompt": PROMPT, "negative_prompt": NEG, "frames": F, "height": H, "width": W,
           "steps": STEPS, "guidance": G, "fwd_timestep": int(t_first), "max_sequence_length": L,
           "pipeline_dit_dtype": "bf16", "gpu": torch.cuda.get_device_name(0), "seconds": secs},
          open(os.path.join(out, tag + ".ref.json"), "w"), indent=1)
print("wrote", tag)

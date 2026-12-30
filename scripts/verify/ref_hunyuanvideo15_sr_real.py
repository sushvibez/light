"""HunyuanVideo 1.5 text to video at the release's recommended settings,
then its super-resolution stage, for diffusion/hunyuanvideo15_sr_real_test.go.

usage: ref_hunyuanvideo15_sr_real.py <pipeline folder> <release folder> <release code> <out dir> <prompt file>
                                     [frames] [steps] [seed] [convert script]

The weights' licence (Tencent Hunyuan Community) does not cover the EU, the
UK or South Korea: run this only on machines outside those territories.

<pipeline folder>: a diffusers HunyuanVideo15Pipeline (480p_t2v: guidance 6,
50 steps by default); <release folder>: tencent/HunyuanVideo-1.5 with
transformer/720p_sr_distilled and upsampler/720p_sr_distilled; <release
code>: a checkout of github.com/Tencent-Hunyuan/HunyuanVideo-1.5 (its
SRTo720pUpsampler); <convert script>: diffusers'
scripts/convert_hunyuan_video1_5_to_diffusers.py (default: next to the
release code), whose renaming loads the release-layout SR transformer into
diffusers' HunyuanVideo15Transformer3DModel. The base stage is diffusers'
pipe() (BF16, CFG) from seeded noise; the SR stage is the release's
HunyuanVideo_1_5_SR_Pipeline loop written out (bilinear resize in BF16 as
there, the upsampler at F32, noise at strength 0.7, the low-resolution
condition zeroed below t = 700, meanflow Euler on shift-2 sigmas, 6 steps,
no guidance), BF16 latents; the timesteps reach diffusers' model in BF16 as
its pipelines pass them (the release passes F32 ones under autocast). TF32 is off. Writes <out>/ref.safetensors,
ref.json, base.mp4 (480p), sr.mp4 (720p) and a few frames as PNG:

  noise, base     the base stage's initial and final latents
  sr_noise        the SR stage's initial latents; lq_noise its condition's noise
  up              the upsampler's output on the BF16-resized latents (the release's path)
  up_f32          the upsampler's output on F32-resized latents
  sr_step<i>      the SR latents after step i; sr the final ones
"""
import importlib.util
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from diffusers import AutoencoderKLHunyuanVideo15, HunyuanVideo15Pipeline, HunyuanVideo15Transformer3DModel
from diffusers.utils import export_to_video

repo, rel, code, out, prompt_file = sys.argv[1:6]
frames = int(sys.argv[6]) if len(sys.argv) > 6 else 121
steps = int(sys.argv[7]) if len(sys.argv) > 7 else 50
seed = int(sys.argv[8]) if len(sys.argv) > 8 else 123
convert = sys.argv[9] if len(sys.argv) > 9 else os.path.join(os.path.dirname(code.rstrip("/")), "convert_hunyuan_video1_5_to_diffusers.py")
sys.path.insert(0, code)
from hyvideo.models.transformers.modules.upsample import SRTo720pUpsampler  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
os.makedirs(out, exist_ok=True)
dev, bf = "cuda", torch.bfloat16
prompt = open(prompt_file, encoding="utf-8").read().strip()
SR = "720p_sr_distilled"
SR_STEPS, SHIFT, STRENGTH = 6, 2.0, 0.7
ref, info = {}, {"prompt": prompt, "frames": frames, "steps": steps, "seed": seed, "sr": SR, "sr_steps": SR_STEPS}


def free():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def sync_time():
    torch.cuda.synchronize()
    return time.time()


# 1. The base stage: diffusers' pipeline at 848 x 480.
pipe = HunyuanVideo15Pipeline.from_pretrained(repo, torch_dtype=bf).to(dev)
H, W = 480, 848
T, h, w = (frames - 1) // 4 + 1, H // 16, W // 16
gen = torch.Generator("cpu").manual_seed(seed)
noise = torch.randn((1, 32, T, h, w), generator=gen, dtype=torch.float32).to(bf)
ref["noise"] = noise.float()
t0 = sync_time()
with torch.no_grad():
    base = pipe(prompt=prompt, height=H, width=W, num_frames=frames, num_inference_steps=steps, latents=noise.to(dev),
                output_type="latent", return_dict=False)[0]
info["base_seconds"] = sync_time() - t0
info["guidance"] = getattr(pipe.guider, "guidance_scale", None)
print(f"base stage: {info['base_seconds']:.1f} s ({steps} steps, guidance {info['guidance']})", flush=True)
ref["base"] = base.float().cpu()
with torch.no_grad():
    pe, pm, pe2, pm2 = pipe.encode_prompt(prompt=prompt, device=dev, dtype=bf, batch_size=1, num_videos_per_prompt=1)
info["text_tokens"], info["glyph_tokens"] = int(pm.sum()), int(pm2.sum())
del pipe
free()

# 2. The SR stage (the release's loop).
spec = importlib.util.spec_from_file_location("hv15convert", convert)
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
sd = load_file(os.path.join(rel, "transformer", SR, "diffusion_pytorch_model.safetensors"))
sd = cv.convert_hyvideo15_transformer_to_diffusers(sd, config=SimpleNamespace(use_meanflow=True))
from accelerate import init_empty_weights  # noqa: E402
with init_empty_weights():
    tr = HunyuanVideo15Transformer3DModel(in_channels=98, out_channels=32, use_meanflow=True, target_size=960, task_type="t2v")
tr.load_state_dict({k: v.to(bf) for k, v in sd.items()}, strict=True, assign=True)
del sd
tr = tr.to(dev).eval()
free()


def generate_crop_size_list(base_size, patch_size=16, max_ratio=4.0):
    num_patches = round((base_size / patch_size) ** 2)
    wp, hp, out = num_patches, 1, []
    while wp > 0:
        if max(wp, hp) / min(wp, hp) <= max_ratio:
            out.append((wp * patch_size, hp * patch_size))
        if (hp + 1) * wp <= num_patches:
            hp += 1
        else:
            wp -= 1
    return out


hr = generate_crop_size_list(960)
ratios = np.array([float(a) / float(b) for a, b in hr])
W2, H2 = hr[int(np.abs(ratios - W / H).argmin())]
h2, w2 = H2 // 16, W2 // 16
info["sr_width"], info["sr_height"] = W2, H2
gen = torch.Generator("cpu").manual_seed(seed)
sr_noise = torch.randn((1, 32, T, h2, w2), generator=gen, dtype=torch.float32).to(bf)
lq_noise = torch.randn((1, 32, T, h2, w2), generator=torch.Generator("cpu").manual_seed(seed + 1), dtype=torch.float32).to(bf)
ref["sr_noise"], ref["lq_noise"] = sr_noise.float(), lq_noise.float()

up = SRTo720pUpsampler.from_pretrained(os.path.join(rel, "upsampler", SR)).to(dev).eval()


def resize(x):
    y = F.interpolate(x.permute(0, 2, 1, 3, 4).reshape(T, 32, h, w), size=(h2, w2), mode="bilinear", align_corners=False)
    return y.reshape(1, T, 32, h2, w2).permute(0, 2, 1, 3, 4)


with torch.no_grad():
    lq = up(resize(base.to(dev)).to(torch.float32))
    ref["up"] = lq.float().cpu()
    ref["up_f32"] = up(resize(base.to(dev).float())).float().cpu()
del up
free()
lq = lq.to(bf)
t = torch.tensor([1000.0], device=dev) * STRENGTH
lq = (1 - t / 1000.0) * lq + (t / 1000.0) * lq_noise.to(dev)
zeros = torch.zeros(1, 33, T, h2, w2, device=dev, dtype=bf)
cond = torch.cat([zeros, lq.to(bf), torch.ones(1, 1, T, h2, w2, device=dev, dtype=bf)], 1)
zero_cond = cond.clone()
zero_cond[:, 33:65] = 0
zero_cond[:, 65] = 0
sig = torch.linspace(1, 0, SR_STEPS + 1)
sig = SHIFT * sig / (1 + (SHIFT - 1) * sig)
ts = (sig[:-1] * 1000).to(dev)
lat = sr_noise.to(dev)
t0 = sync_time()
for i in range(SR_STEPS):
    c = zero_cond if ts[i] < 1000 * STRENGTH else cond
    r = ts[i + 1] if i + 1 < SR_STEPS else torch.tensor(0.0, device=dev)
    with torch.no_grad():
        v = tr(hidden_states=torch.cat([lat, c], 1), image_embeds=torch.zeros(1, 729, 1152, device=dev, dtype=bf),
               timestep=ts[i].expand(1).to(bf), timestep_r=r.expand(1).to(bf), encoder_hidden_states=pe,
               encoder_attention_mask=pm, encoder_hidden_states_2=pe2, encoder_attention_mask_2=pm2, return_dict=False)[0]
    lat = (lat.float() + (sig[i + 1] - sig[i]).item() * v.float()).to(bf)
    ref[f"sr_step{i}"] = lat.float().cpu()
    print(f"sr step {i + 1}/{SR_STEPS} {sync_time() - t0:.1f} s", flush=True)
info["sr_seconds"] = sync_time() - t0
ref["sr"] = lat.float().cpu()
del tr
free()
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))

# 3. Decode (F32 VAE, 256-pixel tiles as the release's examples).
from PIL import Image  # noqa: E402
vae = AutoencoderKLHunyuanVideo15.from_pretrained(os.path.join(repo, "vae"), torch_dtype=torch.float32).to(dev).eval()
vae.enable_tiling()
for name, z in [("base", base), ("sr", lat)]:
    with torch.no_grad():
        vid = vae.decode(z.float().to(dev) / vae.config.scaling_factor, return_dict=False)[0]
    vid = ((vid.float() + 1) / 2).clamp(0, 1)[0].permute(1, 2, 3, 0).cpu().numpy()
    export_to_video(list(vid), os.path.join(out, name + ".mp4"), fps=24)
    for fi in sorted({0, len(vid) // 2, len(vid) - 1}):
        Image.fromarray((vid[fi] * 255).round().astype(np.uint8)).save(os.path.join(out, f"{name}_f{fi:03d}.png"))
    print(name, vid.shape, flush=True)
with open(os.path.join(out, "ref.json"), "w") as f:
    json.dump(info, f, indent=1)
print("done", json.dumps(info)[:400])

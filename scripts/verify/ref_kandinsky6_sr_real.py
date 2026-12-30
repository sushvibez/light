#!/usr/bin/env python3
"""Kandinsky 6.0 VSR (diffusers' Kandinsky6SRPipeline) on the released bundle,
for diffusion/kandinsky6_sr_real_test.go.

The clip: the first <frames> frames of <video>, center-cropped square and
resized to <size> (cv2 INTER_AREA); saved as lq/%05d.png and, in [-1, 1], as
"clip". NABLA attention runs as the compiled kernel does
(kandinsky6_sr_ref.use_sparse_attention). At x2 the clip is one tile.

Per precision (suffix "" for the release's BF16, "32" for an F32 yardstick
without TF32), stages teacher-forced from the BF16 run's inputs:
  lat       encode_video(clip)
  lq        the x2 latent upscaler on the BF16 lat
  in_<s>    step s's latent input (BF16 run), out_<s> the raw transformer
            output on in_<s>, x_<s> PiFlow's step from in_<s> and out_<s>
  mask_<s>  the NABLA block masks of every block at step s (blocks, heads,
            nb, nb), 0 / 1 as F16
  dec       decode_latents of the BF16 run's final latents
  out       the whole pipeline at x2 (frames (1, F, 3, H, W) in [0, 1])
noise: the whole run's noise draw (channel-last). out225: the BF16 pipeline at
x2.25 (4 tiles; its noise is noise225_<tile>). ref.json: timings and peak
memory of the BF16 pipeline (warm).

    python ref_kandinsky6_sr_real.py <bundle> <out dir> <video or frames folder> [frames] [size]
"""
import gc, json, math, os, sys, time

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kandinsky6_sr_ref import use_sparse_attention

import diffusers.models.transformers.transformer_kandinsky6_sr as trmod
import diffusers.pipelines.kandinsky6.pipeline_kandinsky6_sr as pipemod
from diffusers import Kandinsky6SRPipeline

bundle, out, src = sys.argv[1], sys.argv[2], sys.argv[3]
nframes = int(sys.argv[4]) if len(sys.argv) > 4 else 25
size = int(sys.argv[5]) if len(sys.argv) > 5 else 256
os.makedirs(os.path.join(out, "lq"), exist_ok=True)
dev = torch.device(os.environ.get("K6SR_DEVICE", "cuda"))  # cpu: a dry run on the tiny bundle
use_sparse_attention()

cap = None if os.path.isdir(src) else cv2.VideoCapture(src)
names = sorted(os.listdir(src)) if cap is None else []
frames = []
while len(frames) < nframes:
    if cap is None:
        if len(frames) >= len(names):
            break
        f = cv2.imread(os.path.join(src, names[len(frames)]))
    else:
        ok, f = cap.read()
        if not ok:
            break
    h, w = f.shape[:2]
    s = min(h, w)
    f = f[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    f = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out, "lq", f"{len(frames):05d}.png"), f)
    frames.append(f[:, :, ::-1].copy())
assert len(frames) == nframes and (nframes - 1) % 4 == 0, len(frames)
clip = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2)[None].float() / 127.5 - 1  # (1, 3, F, H, W)
vid_in = clip.permute(0, 2, 1, 3, 4)  # (B, F, C, H, W) for preprocess_video
refs = {"clip": clip}
meta = {"frames": nframes, "size": size}

masks = []
orig_mask = trmod.nabla_block_mask


def rec_mask(q, k, sta, thr=0.9, block_size=64):
    bm = orig_mask(q, k, sta, thr, block_size)
    if masks is not None:
        masks.append(bm.to_dense()[0].to(torch.float16).cpu())
    return bm


trmod.nabla_block_mask = rec_mask
if dev.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 40e9:
    # The release decodes 16 pixel frames a segment (several GB of activations
    # per frame at 512 x 512); on a 24 GB card decode 4 at a time. The causal
    # caches make the result the same.
    import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as vaemod
    dec = vaemod.Kandinsky6SRVAE.decode

    def dec4(self, z, return_dict=True):
        vaemod.SEGMENT_FRAMES = 4
        try:
            return dec(self, z, return_dict)
        finally:
            vaemod.SEGMENT_FRAMES = 16

    vaemod.Kandinsky6SRVAE.decode = dec4
    meta["decode_segment_frames"] = 4
noises = []
orig_randn = pipemod.randn_tensor


def rec_randn(*a, **kw):
    n = orig_randn(*a, **kw)
    noises.append(n.float().cpu())
    return n


pipemod.randn_tensor = rec_randn


def stages(pipe, sfx):
    global masks
    dt = pipe.transformer.dtype
    with torch.no_grad():
        lat = pipe.encode_video(clip.to(dev))
        refs["lat" + sfx] = lat.float().cpu()
        lat_src = refs["lat"].to(dev, pipe.vae.dtype)
        lq = pipe.latent_upscaler(lat_src.to(pipe.latent_upscaler.dtype), scale=2, return_dict=False)[0]
        refs["lq" + sfx] = lq.float().cpu()
        if sfx == "":
            g = torch.Generator(dev).manual_seed(1137)
            noise = torch.randn(lq.permute(0, 2, 3, 4, 1).shape, generator=g, device=dev, dtype=dt)
            x = math.sqrt(1 - 0.7 ** 2) * lq.permute(0, 2, 3, 4, 1).to(dt) + 0.7 * noise
            refs["tf_noise"] = noise.float().cpu()
            refs["in_0"] = x.float().cpu()
        timesteps, _ = pipemod.retrieve_timesteps(pipe.scheduler, 2, dev)
        for s, t in enumerate(timesteps):
            x = refs[f"in_{s}"].to(dev, dt)
            inp = torch.cat([x, torch.zeros_like(x), torch.zeros((*x.shape[:-1], 1), dtype=dt, device=dev)], dim=-1)
            masks = []
            u = pipe.transformer(hidden_states=inp, timestep=t.expand(1), return_dict=False)[0]
            refs[f"mask{sfx}_{s}"] = torch.stack(masks)
            masks = None
            refs[f"out{sfx}_{s}"] = u.float().cpu()
            # The scheduler's step at this index (step_index follows the calls).
            pipe.scheduler._step_index = s
            xn = pipe.scheduler.step(u, t, x, return_dict=False)[0]
            refs[f"x{sfx}_{s}"] = xn.float().cpu()
            if sfx == "" and s + 1 < len(timesteps):
                refs[f"in_{s + 1}"] = xn.float().cpu()
        fin = refs["x_1"].to(dev).permute(0, 4, 1, 2, 3)
        refs["dec" + sfx] = pipe.decode_latents(fin).float().cpu()
        noises.clear()
        o = pipe(video=vid_in, resolution_scale=2, num_inference_steps=2,
                 generator=torch.Generator(dev).manual_seed(7), output_type="pt").frames
        refs["final" + sfx] = o.float().cpu()
        if sfx == "":
            refs["noise"] = noises[0]
    print(sfx or "bf16", "stages done", flush=True)


def load(dtype, offload=False):
    p = Kandinsky6SRPipeline.from_pretrained(bundle, torch_dtype=dtype)
    # Only the x2 upscaler runs (x2 and x2.25); scales.index(2) is 0.
    p.latent_upscaler._models = torch.nn.ModuleList([p.latent_upscaler._models[0]])
    if offload and dev.type == "cuda":
        p.enable_model_cpu_offload()  # the F32 yardstick on a 24 GB card
    else:
        p.to(dev)
    p.set_progress_bar_config(disable=True)
    return p


# 1. The release: BF16.
pipe = load(torch.bfloat16)
meta["load_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0
masks = None
stages(pipe, "")
with torch.no_grad():
    for scale, key in ((2, "x2"), (2.25, "x225")):
        cuda = dev.type == "cuda"
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        noises.clear()
        t0 = time.time()
        o = pipe(video=vid_in, resolution_scale=scale, num_inference_steps=2,
                 generator=torch.Generator(dev).manual_seed(7), output_type="pt").frames
        if cuda:
            torch.cuda.synchronize()
        meta[key] = {"seconds": time.time() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else 0,
                     "tiles": len(noises)}
        if scale == 2.25:
            refs["out225"] = o.half().cpu()
            for i, n in enumerate(noises):
                refs[f"noise225_{i}"] = n
        print(key, meta[key], flush=True)
del pipe
gc.collect()
if dev.type == "cuda":
    torch.cuda.empty_cache()

# 2. F32 yardstick (no TF32).
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
pipe = load(torch.float32, offload=True)
stages(pipe, "32")
for s in range(2):
    a, b = refs[f"mask_{s}"], refs[f"mask32_{s}"]
    meta[f"mask_step{s}"] = {"kept_bf16": float(a.float().mean()), "kept_f32": float(b.float().mean()),
                             "differ": int((a != b).sum()), "entries": a.numel()}
print(json.dumps(meta, indent=1))
save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w"), indent=1)

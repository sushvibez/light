#!/usr/bin/env python3
"""Matrix-Game 4.0 on real weights for diffusion/matrixgame_real_test.go,
from the release's own code (github.com/SkyworkAI/Matrix-Game,
Matrix-Game-4/, Apache 2.0), on CUDA.

    python -I scripts/verify/ref_matrixgame_real.py <Matrix-Game-4 checkout> <base dir> \
        <scene model.safetensors> <sink.png> <low-poly frames dir> <out dir> [scene]

base dir: Wan2.2-Fun-5B-Control's config.json, models_t5_umt5-xxl-enc-bf16.pth,
Wan2.2_VAE.pth and google/umt5-xxl/. The frames dir holds 864 x 480 PNGs
(frame_0000.png ..., 1 + 4k of them).

1. The release's quality preset as matrix-game render runs it
   (ModelComponents: BF16 DiT, native runtime, BF16 Wan VAE, the fixed
   caption through BF16 UMT5, the sink image encoded on its own), streamed
   through CastleStream.push chunk by chunk with explicit initial noise
   (seeded) and its own re-noising generator. Every DiT call is recorded
   (input, timestep, x0) with every re-noising draw, each chunk's control
   latent and denoised latent, and the decoded frames of the first two and
   last chunks; the push times and peak memory are measured.
2. The F32 yardstick: the same DiT at F32 teacher-forced on the BF16 run's
   inputs (the same sink, each step's recorded input, each chunk's recorded
   latent for the clean cache write), through the release's
   WanDiffusionWrapper / CausalV2VRollout caches, recording x0.
3. The release's F32 free run from the same noise, chunk by chunk.
Writes <out>/ref.safetensors and ref.json.
"""
import argparse
import glob
import json
import os
import sys
import time

repo = os.path.abspath(sys.argv[1])
base, ckpt, sink_path, frames_dir, out = (os.path.abspath(a) for a in sys.argv[2:7])
scene = sys.argv[7] if len(sys.argv) > 7 else "castle"
sys.path.insert(0, repo)

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from matrix_game.scenes import add_model_arguments, resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.stream import CastleStream
from matrix_game.inference.preprocessing import crop_and_resize, frames_to_tensor, tensor_to_uint8

os.makedirs(out, exist_ok=True)
parser = argparse.ArgumentParser()
add_model_arguments(parser)
args = parser.parse_args(["--scene", scene, "--resources", out, "--preset", "quality", "--model-dir", base,
                          "--checkpoint", ckpt, "--sink-image", sink_path])
resolve_model_arguments(args)
print("config:", args.scene, args.vae_backend, args.dit_runtime, args.steps, args.first_steps, args.sink_mode,
      args.sink_rope_mode, flush=True)

t0 = time.time()
comp = ModelComponents(args)
comp.load()
torch.cuda.synchronize()
print(f"loaded in {time.time() - t0:.1f} s; memory {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

paths = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
frames = [crop_and_resize(Image.open(p).convert("RGB"), 480, 864) for p in paths]
assert (len(frames) - 1) % 4 == 0, len(frames)
chunks = [frames[:1]] + [frames[i:i + 4] for i in range(1, len(frames), 4)]
ref = {"prompt": comp.prompt.float().cpu(), "sink": comp.sink_latent.float().cpu()}

# Record the DiT calls and re-noising draws of the stream.
calls = []


class Rec(torch.nn.Module):
    def __init__(self, g):
        super().__init__()
        self.g = g

    @property
    def model(self):  # frame_seq_length_of / init_kv_cache read generator.model
        return self.g.model

    def get_scheduler(self):
        return self.g.get_scheduler()

    def forward(self, **kw):
        flow, pred = self.g(**kw)
        calls.append(dict(x=kw["noisy_image_or_video"].float().cpu(), t=float(kw["timestep"].flatten()[0]),
                          drop=bool(kw.get("drop_control", False)), x0=pred.float().cpu(),
                          start=int(kw.get("current_start") or 0)))
        return flow, pred


draws = []
gen = comp.gen
sched = gen.get_scheduler()
orig_add_noise = sched.add_noise


def add_noise(x, noise, t):
    draws.append(noise.float().cpu())
    return orig_add_noise(x, noise, t)


sched.add_noise = add_noise
rec = Rec(gen)
torch.cuda.reset_peak_memory_stats()
stream = CastleStream(rec, comp.vae, comp.prompt, seed=0, vae_backend=args.vae_backend, steps=args.steps,
                      first_steps=args.first_steps, sink_latent=comp.sink_latent, sink_mode=args.sink_mode,
                      sink_rope_mode=args.sink_rope_mode)
rng = torch.Generator("cpu").manual_seed(1234)
secs, rgb_all = [], []
written = 0
for i, raw in enumerate(chunks):
    noise = torch.randn((1, 1, 48, 30, 54), generator=rng)
    n0, d0 = len(calls), len(draws)
    torch.cuda.synchronize()
    ts = time.time()
    res = stream.push(frames_to_tensor(raw), frame_start=written, initial_noise=noise)
    torch.cuda.synchronize()
    secs.append(time.time() - ts)
    written += len(raw)
    ref[f"c{i}.noise"] = noise
    ref[f"c{i}.control"] = res.control.float().cpu()
    ref[f"c{i}.pred"] = res.latent.float().cpu()
    steps = [c for c in calls[n0:] if not c["drop"]]
    for k, c in enumerate(steps):
        ref[f"c{i}.s{k}.x"] = c["x"]
        ref[f"c{i}.s{k}.t"] = torch.tensor([c["t"]])
        ref[f"c{i}.s{k}.x0"] = c["x0"]
    for k, d in enumerate(draws[d0:]):
        ref[f"c{i}.renoise{k}"] = d.reshape(1, 1, 48, 30, 54)
    rgb = tensor_to_uint8(res.pixels)
    rgb_all.append(rgb)
    if i in (0, 1, len(chunks) - 1):
        ref[f"c{i}.rgb"] = torch.from_numpy(rgb.copy())
peak = torch.cuda.max_memory_allocated() / 2**30
print(f"{len(chunks)} chunks; push seconds first {secs[0]:.3f}, mean after {np.mean(secs[1:]):.3f}; peak {peak:.2f} GiB",
      flush=True)
stream.close()
video = np.concatenate(rgb_all)
try:
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(os.path.join(out, "release.mp4"), (864, 480), fps=24, codec="libx264",
                                    pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1,
                                    output_params=["-crf", "16"])
    w.send(None)
    for f in video:
        w.send(f.tobytes())
    w.close()
except Exception as e:  # noqa: BLE001
    print("no video written:", e)

meta = dict(scene=scene, steps=list(args.steps), first_steps=list(args.first_steps), sink_mode=args.sink_mode,
            sink_rope_mode=args.sink_rope_mode, chunks=len(chunks), frames=len(frames), push_seconds=secs,
            peak_gib=peak, torch=torch.__version__, gpu=torch.cuda.get_device_name(0))

# 2. The F32 yardstick, teacher-forced on the BF16 run.
sched.add_noise = orig_add_noise
del stream, rec, gen, comp.gen
torch.cuda.empty_cache()
from matrix_game.inference.loading import build_dit
from matrix_game.inference.rollout import CausalV2VRollout, set_attention_window, warp_steps
from matrix_game.inference.sink_policy import rope_positions_needed
from matrix_game.inference.wrappers import frame_seq_length_of

g32 = build_dit(base, ckpt, is_causal=True, dtype="float32", timestep_shift=5,
                ckpt_keys=("generator_ema",)).to("cuda").eval().requires_grad_(False)
s32 = g32.get_scheduler()
roll = CausalV2VRollout(g32, s32, warp_steps(s32, list(args.steps)), warp_steps(s32, list(args.first_steps)),
                        local_attn_size=21, sink_size=1, sink_rope_mode=args.sink_rope_mode, memory_mode="none",
                        rope_max_len=rope_positions_needed(args.sink_rope_mode, 8192))
set_attention_window(g32, 21, 1)
roll._prepare_rope()
fsl = frame_seq_length_of(g32, 30, 54)
kv, xc = roll._caches(1, 21, fsl, torch.float32, torch.device("cuda"))
for cache in kv:
    cache["k_sink_raw"] = torch.zeros_like(cache["k"][:, :fsl])
prompt32 = comp.prompt.float()
off = int(args.sink_mode == "kv_only")
cu = lambda name: ref[name].to("cuda")  # noqa: E731
with torch.no_grad():
    if off:
        g32(noisy_image_or_video=cu("sink"), conditional_dict={"prompt_embeds": prompt32},
            timestep=torch.zeros(1, 1, device="cuda"), drop_control=True, kv_cache=kv, crossattn_cache=xc,
            current_start=0, sink_rope_mode=args.sink_rope_mode)
    for i in range(len(chunks)):
        cond = {"prompt_embeds": prompt32, "control_latent": cu(f"c{i}.control")}
        common = dict(kv_cache=kv, crossattn_cache=xc, current_start=(i + off) * fsl,
                      sink_rope_mode=args.sink_rope_mode)
        k = 0
        while f"c{i}.s{k}.x" in ref:
            t = torch.full((1, 1), float(ref[f"c{i}.s{k}.t"][0]), device="cuda")
            _, x0 = g32(noisy_image_or_video=cu(f"c{i}.s{k}.x"), conditional_dict=cond, timestep=t, **common)
            ref[f"f32.c{i}.s{k}.x0"] = x0.float().cpu()
            k += 1
        g32(noisy_image_or_video=cu(f"c{i}.pred"), conditional_dict=cond, timestep=torch.zeros(1, 1, device="cuda"),
            drop_control=True, **common)


def rel(a, b):
    return float((a - b).norm() / b.norm())


# 3. The release's own F32 free run from the same noise (its re-noising
# draws replayed: the device generator draws in the DiT's dtype), the
# like-for-like reference for Light's free run. BF16 and F32 part ways
# within a chunk or two (the history feeds every later chunk).
orig_add_noise = s32.add_noise
cur = {"i": 0, "k": 0}


def replay(x, noise, t):
    r = ref[f"c{cur['i']}.renoise{cur['k']}"].to(x.device, x.dtype).reshape(noise.shape)
    cur["k"] += 1
    return orig_add_noise(x, r, t)


s32.add_noise = replay
fs = CastleStream(g32, comp.vae, prompt32, seed=0, vae_backend=args.vae_backend, steps=args.steps,
                  first_steps=args.first_steps, sink_latent=comp.sink_latent.float(), sink_mode=args.sink_mode,
                  sink_rope_mode=args.sink_rope_mode)
free = []
written = 0
for i, raw in enumerate(chunks):
    cur.update(i=i, k=0)
    res = fs.push(frames_to_tensor(raw), frame_start=written, initial_noise=ref[f"c{i}.noise"])
    written += len(raw)
    ref[f"f32free.c{i}.pred"] = res.latent.float().cpu()
    free.append(rel(ref[f"f32free.c{i}.pred"], ref[f"c{i}.pred"]))
fs.close()
meta["f32_vs_bf16_free_rel"] = free
print("release F32 vs BF16 free run, latent rel L2 per chunk:", " ".join(f"{e:.3f}" for e in free), flush=True)


yard = [rel(ref[k[4:]], ref[k]) for k in ref if k.startswith("f32.")]
meta["bf16_vs_f32_x0_rel"] = dict(mean=float(np.mean(yard)), max=float(np.max(yard)))
print("release BF16 vs F32 x0 (teacher-forced): rel L2 mean %.4f max %.4f" % (np.mean(yard), np.max(yard)), flush=True)
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
with open(os.path.join(out, "ref.json"), "w") as f:
    json.dump(meta, f, indent=1)
print("wrote", out)

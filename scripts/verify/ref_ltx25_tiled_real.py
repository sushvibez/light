#!/usr/bin/env python3
"""Real-weight reference for diffusion/ltx25_tiled_real_test.go: LTX-2.5's
diffusion decoder (Lightricks/LTX-2.5-Diffusers, gated: accept its licence
on the Hub first) decoding with diffusers' default tiling (enable_tiling:
768 x 768 x 80 tiles, starts 704 px and 56 frames apart), F32, NATTEN's
kernels (LTX_DECODER_PROC=flex: diffusers' FlexAttention processor), one
x0 step from the noise it draws per tile.

The latents are the video VAE's (mode, BF16, tiled encode) of a drawn
clip: moving coloured discs over gradients and stripes, no photographs.
Downloads vae/ and diffusion_decoder/ only (a few GB).

    python -I scripts/verify/ref_ltx25_tiled_real.py <out_dir> [repo or folder]

Environment: SIZE (WxH, default 1280x768), FRAMES (default 97), SEED (42),
LTX_UNTILED=1 also decodes untiled (time, memory, and the tiled output's
distance from it, with its own noise).

Writes <out_dir>/ref.safetensors (z, noise<i> per tile, video (1, 3, F,
H, W) in about [-1, 1]) and meta.json (tiles, decode_s, peak_gib, ...).
"""
import json, math, os, sys, time

import torch
from diffusers import AutoencoderKLLTX2Video
from diffusers.models.autoencoders import ltx2_diffusion_decoder as ddm
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "Lightricks/LTX-2.5-Diffusers"
W, H = map(int, os.environ.get("SIZE", "1280x768").split("x"))
NF = int(os.environ.get("FRAMES", "97"))
SEED = int(os.environ.get("SEED", "42"))
os.makedirs(out_dir, exist_ok=True)
local = repo if os.path.isdir(repo) else snapshot_download(repo, allow_patterns=["model_index.json", "vae/*",
                                                                                   "diffusion_decoder/*"])


def clip():
    t = torch.linspace(0, 1, NF).view(NF, 1, 1)
    y = torch.linspace(-1, 1, H).view(1, H, 1)
    x = torch.linspace(-W / H, W / H, W).view(1, 1, W)
    r = 0.5 + 0.5 * torch.sin(3 * x + 4 * t) * torch.cos(2 * y)
    g = 0.5 + 0.4 * torch.sign(torch.sin(18 * (x + y) + 6 * t))
    b = 0.5 + 0.5 * torch.cos(5 * y - 3 * t) + 0 * x
    img = torch.stack([r, g, b], 0)  # (3, F, H, W)
    for k, col in enumerate(([1, 0.2, 0.1], [0.1, 0.9, 0.3], [0.2, 0.3, 1.0])):
        cx = -1.2 + 2.4 * t * (k + 1) / 3 + 0.3 * k
        cy = 0.5 * torch.sin(2 * math.pi * t + k)
        disc = (((x - cx) ** 2 + (y - cy) ** 2) < (0.25 - 0.05 * k) ** 2).float()
        for c in range(3):
            img[c] = img[c] * (1 - disc) + col[c] * disc
    return (img.clamp(0, 1) * 2 - 1).unsqueeze(0)  # (1, 3, F, H, W)


vae = AutoencoderKLLTX2Video.from_pretrained(local, subfolder="vae", torch_dtype=torch.bfloat16).to("cuda")
vae.enable_tiling()
with torch.no_grad():
    z = vae.encode(clip().to("cuda", torch.bfloat16)).latent_dist.mode().float()
del vae
torch.cuda.empty_cache()
print("latents", tuple(z.shape))

dec = ddm.LTX2VideoDiffusionDecoderModel.from_pretrained(local, subfolder="diffusion_decoder",
                                                        torch_dtype=torch.float32).to("cuda").eval()
proc = os.environ.get("LTX_DECODER_PROC", "natten")
if proc == "natten":
    dec.set_attn_processor(ddm.LTX2VideoVaeNeighborhoodNattenProcessor())
draws = []
orig = ddm.randn_tensor


def capture(*a, **k):
    x = orig(*a, **k)
    draws.append(x.detach().float().cpu().clone())
    return x


ddm.randn_tensor = capture


def run(tiled):
    dec.enable_tiling() if tiled else dec.disable_tiling()
    draws.clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        v = dec.decode(z, generator=torch.Generator().manual_seed(SEED), return_dict=False)[0]
    torch.cuda.synchronize()
    return v.float().cpu(), time.time() - t0, torch.cuda.max_memory_allocated() / 2**30


run(True)  # warm-up (NATTEN's kernels load and tune)
video, secs, peak = run(True)
noise = list(draws)
meta = dict(repo=repo, width=W, height=H, frames=NF, seed=SEED, processor=proc, tiles=len(noise), decode_s=secs,
            peak_gib=peak, latents=list(z.shape), video=list(video.shape))
print(f"tiled: {len(noise)} tiles, video {tuple(video.shape)}, {secs:.1f} s, peak {peak:.1f} GiB")
if os.environ.get("LTX_UNTILED") == "1":
    try:
        uv, us, upk = run(False)
        meta.update(untiled_s=us, untiled_peak_gib=upk, tiled_vs_untiled_max=(uv - video).abs().max().item(),
                    tiled_vs_untiled_rms=((uv - video).pow(2).mean().sqrt() / uv.pow(2).mean().sqrt()).item())
        print(f"untiled: {us:.1f} s, peak {upk:.1f} GiB; tiled vs untiled (own noise) max {meta['tiled_vs_untiled_max']:.3g}")
        del uv
    except torch.OutOfMemoryError as e:
        meta["untiled"] = f"out of memory: {e}"[:200]
        print("untiled: out of memory")
out = {"z": z.cpu().contiguous(), "video": video.contiguous()}
for i, n in enumerate(noise):
    out[f"noise{i}"] = n.contiguous()
save_file(out, os.path.join(out_dir, "ref.safetensors"))
json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
# A few frames for a look (PNG, 0..255).
try:
    from PIL import Image
    v = ((video[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).numpy()
    for f in (0, NF // 2, NF - 1):
        Image.fromarray(v[f]).save(os.path.join(out_dir, f"frame{f:03d}.png"))
except Exception as e:  # noqa: BLE001
    print("frames not saved:", e)

#!/usr/bin/env python3
"""IP-Adapter SDXL real-weight reference (Colab GPU, diffusers F32, TF32
off) for models/ip_adapter_real_test.go.

    python scripts/colab/ip_adapter_check.py <out_dir>

stabilityai/stable-diffusion-xl-base-1.0 with h94/IP-Adapter's
sdxl_models/ip-adapter_sdxl.safetensors and its image_encoder (OpenCLIP
ViT-bigG), load_ip_adapter + set_ip_adapter_scale(IP_SCALE, 0.6), DDIM (the
SDXL scheduler config as DDIM, final alpha = alphas_cumprod[0], as Light),
IP_SIZE (1024) square, IP_STEPS (20) steps, guidance 5, from saved noise.
The image prompt is a drawn picture (ip_image.png: a red-and-white
lighthouse at sunset, written here) and the text prompt is short so the
image steers. Also runs the same noise without the adapter (scale 0) as a
control. The pipeline runs with model CPU offload (F32 SDXL and the bigG
encoder do not fit an L4 together).

<out_dir>/ip_adapter.ref.safetensors holds the noise and images,
ip_adapter.ref.json the settings, local paths and per-step times. Then:

    LIGHT_IP_ADAPTER_REF=<out_dir> go test ./models -run TestIPAdapterSDXLRealMatchesDiffusers -v -timeout 1h
"""
import json, os, sys, time

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image, ImageDraw
from safetensors.torch import save_file
from diffusers import DDIMScheduler, StableDiffusionXLPipeline

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
BASE = "stabilityai/stable-diffusion-xl-base-1.0"
S = int(os.environ.get("IP_SIZE", 1024))
STEPS = int(os.environ.get("IP_STEPS", 20))
G, SCALE = 5.0, float(os.environ.get("IP_SCALE", 0.6))
PROMPT = "a photo, best quality"

# The image prompt: a lighthouse at sunset, drawn.
im = Image.new("RGB", (512, 512))
d = ImageDraw.Draw(im)
for y in range(512):
    d.line([(0, y), (511, y)], fill=(255, 120 + y // 6, 60 + y // 8) if y < 330 else (30, 60, 110 + (y - 330) // 4))
d.ellipse((330, 230, 430, 330), fill=(255, 220, 120))
d.polygon([(220, 420), (250, 140), (290, 140), (320, 420)], fill=(240, 240, 240))
for y0 in (180, 260, 340):
    d.polygon([(250 - (y0 - 140) // 9, y0), (290 + (y0 - 140) // 9, y0), (296 + (y0 - 140) // 9, y0 + 35),
               (244 - (y0 - 140) // 9, y0 + 35)], fill=(200, 30, 30))
d.rectangle((240, 110, 300, 140), fill=(40, 40, 40))
d.polygon([(235, 110), (270, 80), (305, 110)], fill=(200, 30, 30))
d.polygon([(150, 512), (210, 400), (330, 400), (390, 512)], fill=(70, 60, 50))
img_path = os.path.join(out, "ip_image.png")
im.save(img_path)

adapter = hf_hub_download("h94/IP-Adapter", "sdxl_models/ip-adapter_sdxl.safetensors")
enc_dir = os.path.join(snapshot_download("h94/IP-Adapter", allow_patterns=["sdxl_models/image_encoder/*"]),
                       "sdxl_models", "image_encoder")
# The fp16 files, upcast (Light reads the same ones; the F32 files are a second 14 GB download).
pipe = StableDiffusionXLPipeline.from_pretrained(BASE, torch_dtype=torch.float32, variant="fp16")
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, set_alpha_to_one=False, clip_sample=False)
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl.safetensors",
                     image_encoder_folder="image_encoder")
pipe.enable_model_cpu_offload()
tensors, meta = {}, {"base": BASE, "adapter": adapter, "encoder": enc_dir, "size": S, "steps": STEPS, "guidance": G,
                     "scale": SCALE, "prompt": PROMPT}
g = torch.Generator("cpu").manual_seed(11)
noise = torch.randn(1, 4, S // 8, S // 8, generator=g)
tensors["noise"] = noise
for name, sc in (("ip", SCALE), ("no_ip", 0.0)):
    pipe.set_ip_adapter_scale(sc)
    ts = []

    def cb(p, i, t, k):
        torch.cuda.synchronize()
        ts.append(time.perf_counter())
        return k
    t0 = time.perf_counter()
    with torch.no_grad():
        img = pipe(PROMPT, ip_adapter_image=im, height=S, width=S, num_inference_steps=STEPS, guidance_scale=G,
                   latents=noise.clone().to("cuda"), output_type="pt", callback_on_step_end=cb).images
    steps = np.diff([t0] + ts)
    meta[name] = {"total_s": time.perf_counter() - t0, "step_s": float(np.median(steps[1:]))}
    tensors[name] = img[0].float().cpu().contiguous()
    Image.fromarray((img[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(
        os.path.join(out, f"diffusers_{name}.png"))
    print(name, meta[name], "peak allocated %.2f GiB" % (torch.cuda.max_memory_allocated() / 2**30), flush=True)
save_file(tensors, os.path.join(out, "ip_adapter.ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ip_adapter.ref.json"), "w"), indent=1)
print("wrote", out, flush=True)

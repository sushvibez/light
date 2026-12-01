#!/usr/bin/env python3
"""Tiny IP-Adapter references (diffusers, CPU, F32) for
models/ip_adapter_test.go.

    python -I scripts/verify/ref_ip_adapter.py <models/testdata>

Writes <models/testdata>/ip-adapter-tiny/: a seeded tiny
CLIPVisionModelWithProjection (image_encoder/, 32 px, projection 24) and
two IP-Adapter files in h94/IP-Adapter's safetensors layout (image_proj.proj
/ image_proj.norm: ImageProjection with 4 tokens; ip_adapter.<1, 3, ...>
.to_k_ip / .to_v_ip for each cross-attention in attn_processors order) for
the tiny SD 1.5 (sd15.safetensors) and SDXL (sdxl.safetensors) pipelines of
<models/testdata>. Then runs StableDiffusionPipeline /
StableDiffusionXLPipeline after load_ip_adapter at 48 x 32, 4 DDIM steps,
guidance 5, explicit latents, with sd-edit-init.png as the image prompt at
scale 0.6 (and SDXL also at 1.0), and writes ip-adapter.json.
"""
import json, os, shutil, sys
import torch
from PIL import Image
from safetensors.torch import save_file
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

td = sys.argv[1]
out = os.path.join(td, "ip-adapter-tiny")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(out)
torch.manual_seed(0)
enc = CLIPVisionModelWithProjection(CLIPVisionConfig(
    image_size=32, patch_size=8, hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4,
    projection_dim=24, hidden_act="quick_gelu")).eval()
enc.save_pretrained(os.path.join(out, "image_encoder"), safe_serialization=True)

W, H, steps, g = 48, 32, 4, 5.0
prompt = "a red cube on a blue table"
img = Image.open(os.path.join(td, "sd-edit-init.png")).convert("RGB")
r = lambda a: [round(v, 7) for v in a.flatten().tolist()]


def adapter(unet, name, seed):
    """A random IP-Adapter state dict for unet, saved as name."""
    torch.manual_seed(seed)
    cross = unet.config.cross_attention_dim
    sd = {"image_proj.proj.weight": 0.2 * torch.randn(4 * cross, 24), "image_proj.proj.bias": 0.1 * torch.randn(4 * cross),
          "image_proj.norm.weight": 1 + 0.1 * torch.randn(cross), "image_proj.norm.bias": 0.1 * torch.randn(cross)}
    key = 1
    for pname in unet.attn_processors.keys():
        if pname.endswith("attn1.processor"):
            continue
        mod = unet.get_submodule(pname[: -len(".processor")])
        hidden = mod.to_q.out_features
        sd[f"ip_adapter.{key}.to_k_ip.weight"] = 0.3 * torch.randn(hidden, cross)
        sd[f"ip_adapter.{key}.to_v_ip.weight"] = 0.3 * torch.randn(hidden, cross)
        key += 2
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(out, name))
    return key // 2


res = {"width": W, "height": H, "steps": steps, "guidance": g, "prompt": prompt}
for kind, cls, folder, seed in (("sd15", StableDiffusionPipeline, "sd-tiny-pipe", 71),
                                ("sdxl", StableDiffusionXLPipeline, "sdxl-tiny-pipe", 72)):
    pipe = cls.from_pretrained(os.path.join(td, folder), torch_dtype=torch.float32)
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    n = adapter(pipe.unet, kind + ".safetensors", seed)
    pipe.load_ip_adapter(out, subfolder="", weight_name=kind + ".safetensors", image_encoder_folder="image_encoder")
    torch.manual_seed(seed)
    noise = torch.randn(1, 4, H // 2, W // 2)
    runs = {}
    for scale in (0.6, 1.0):
        pipe.set_ip_adapter_scale(scale)
        with torch.no_grad():
            im = pipe(prompt=prompt, height=H, width=W, num_inference_steps=steps, guidance_scale=g,
                      ip_adapter_image=img, latents=noise.clone(), output_type="pt").images
        runs[str(scale)] = r(im)
        print(kind, n, "cross-attentions, scale", scale, tuple(im.shape), im.mean().item())
    with torch.no_grad():
        px = pipe.feature_extractor(img, return_tensors="pt").pixel_values
        emb = pipe.image_encoder(px).image_embeds
        tokens = pipe.unet.encoder_hid_proj.image_projection_layers[0](emb)
    res[kind] = {"noise": r(noise), "images": runs, "pixels": r(px), "image_embeds": r(emb), "tokens": r(tokens)}
json.dump(res, open(os.path.join(td, "ip-adapter.json"), "w"))

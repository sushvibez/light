#!/usr/bin/env python3
"""FLUX.1 IP-Adapter (XLabs-AI/flux-ip-adapter layout) reference on a tiny
pipeline (diffusers FluxPipeline.load_ip_adapter, CPU, F32) for
diffusion/flux_test.go (TestFluxIPAdapterTinyMatchesDiffusers).

    python -I scripts/verify/ref_flux_ip_adapter.py <diffusion/testdata> <out.json>

Writes <diffusion/testdata>/flux-ip-tiny.safetensors: a seeded adapter in
XLabs' key layout (ip_adapter_proj_model.proj / .norm: ImageProjection to 4
tokens of joint_attention_dim; double_blocks.<n>.processor.
ip_adapter_double_stream_k_proj / _v_proj with biases, one per double
block) for flux-cn-tiny/transformer (3 double, 2 single blocks, guidance
embeddings) with the rest of flux-tiny-pipe; the image encoder is
models/testdata/ip-adapter-tiny/image_encoder (tiny CLIP vision, projection
24). Runs FluxPipeline at 32 x 32 for 3 steps, guidance 3.5, explicit
latents, flux2-ref.png as the image prompt: at IP scale 1.0, and at 0.7 with
true CFG 3 on an empty negative prompt (the negative pass gets a black
image's tokens). Also the image tokens.
"""
import json, os, sys
import torch
from PIL import Image
from safetensors.torch import save_file
from diffusers import FluxPipeline, FluxTransformer2DModel

td, out_json = sys.argv[1], sys.argv[2]
enc_dir = os.path.abspath(os.path.join(td, "..", "..", "models", "testdata", "ip-adapter-tiny", "image_encoder"))
W, H, steps, max_len, prompt, g = 32, 32, 3, 16, "a red cube on a blue table", 3.5

tr = FluxTransformer2DModel.from_pretrained(os.path.join(td, "flux-cn-tiny", "transformer"), torch_dtype=torch.float32)
pipe = FluxPipeline.from_pretrained(os.path.join(td, "flux-tiny-pipe"), transformer=tr, torch_dtype=torch.float32)
D, inner, n_double = tr.config.joint_attention_dim, tr.inner_dim, tr.config.num_layers

torch.manual_seed(111)
sd = {"ip_adapter_proj_model.proj.weight": 0.2 * torch.randn(4 * D, 24),
      "ip_adapter_proj_model.proj.bias": 0.1 * torch.randn(4 * D),
      "ip_adapter_proj_model.norm.weight": 1 + 0.1 * torch.randn(D),
      "ip_adapter_proj_model.norm.bias": 0.1 * torch.randn(D)}
for i in range(n_double):
    for kv in ("k", "v"):
        sd[f"double_blocks.{i}.processor.ip_adapter_double_stream_{kv}_proj.weight"] = 0.3 * torch.randn(inner, D)
        sd[f"double_blocks.{i}.processor.ip_adapter_double_stream_{kv}_proj.bias"] = 0.1 * torch.randn(inner)
save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(td, "flux-ip-tiny.safetensors"))

pipe.load_ip_adapter(td, weight_name="flux-ip-tiny.safetensors", subfolder="",
                     image_encoder_pretrained_model_name_or_path=enc_dir, image_encoder_dtype=torch.float32)
img = Image.open(os.path.join(td, "flux2-ref.png")).convert("RGB")
torch.manual_seed(112)
lat = torch.randn(1, 1, H, W)  # tiny-flux-pipe's VAE: 1 latent channel, 1x
packed = lat.view(1, 1, H // 2, 2, W // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, (H // 2) * (W // 2), 4)
runs = {}
for name, scale, tcfg in (("scale1", 1.0, 1.0), ("scale07_truecfg3", 0.7, 3.0)):
    pipe.set_ip_adapter_scale(scale)
    kw = dict(negative_prompt="", true_cfg_scale=tcfg) if tcfg > 1 else {}
    with torch.no_grad():
        im = pipe(prompt=prompt, height=H, width=W, num_inference_steps=steps, guidance_scale=g,
                  max_sequence_length=max_len, latents=packed.clone(), ip_adapter_image=img, output_type="pt",
                  **kw).images
    runs[name] = im
    print(name, tuple(im.shape), im.mean().item())
with torch.no_grad():
    pipe.set_ip_adapter_scale(0.0)
    base = pipe(prompt=prompt, height=H, width=W, num_inference_steps=steps, guidance_scale=g,
                max_sequence_length=max_len, latents=packed.clone(), ip_adapter_image=img, output_type="pt").images
    emb = pipe.encode_image(img, "cpu", 1)
    tokens = tr.encoder_hid_proj.image_projection_layers[0](emb)
    black = pipe.encode_image(Image.new("RGB", (W, H)), "cpu", 1)
    neg_tokens = tr.encoder_hid_proj.image_projection_layers[0](black)
print("IP changes the image by", (runs["scale1"] - base).abs().max().item())
r = lambda a: [round(v, 7) for v in a.flatten().tolist()]
json.dump({"prompt": prompt, "width": W, "height": H, "steps": steps, "max_seq_len": max_len, "guidance": g,
           "latents": r(lat), "latents_shape": list(lat.shape), "tokens": r(tokens), "neg_tokens": r(neg_tokens),
           "images": {k: r(v) for k, v in runs.items()}}, open(out_json, "w"))

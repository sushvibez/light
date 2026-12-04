#!/usr/bin/env python3
"""Qwen-Image 2.1 references (diffusers 0.42.1 + transformers, CPU, F32) for
diffusion/qwenimage21_fp8_test.go and qwenimage21_edit_test.go.

    python -I scripts/verify/ref_qwenimage21_fp8.py diffusion/testdata

Reads the tiny pipeline of ref_qwenimage21_pipe.py (text encoder, VAE,
scheduler; Qwen-Image-2.1's processor from the Hub cache) and writes to
<testdata>/qwenimage21-tiny:

  transformer/            another tiny transformer, BF16 as the release is, with
                          64-wide heads (the CUDA attention kernel's)
  comfy-fp8.safetensors   the same weights in ComfyUI's scaled-FP8 layout: F8_E4M3
                          <name>.weight, scalar F32 <name>.weight_scale, U8
                          <name>.comfy_quant (JSON), gate_layer and proj fused as
                          img_mlp.gate_up (gate rows first), three linears and
                          the norms BF16
  ref1.png, ref2.png      an RGBA and an RGB condition image
  ref.safetensors, ref.json

Every case is 64 x 96 from one noise (edit2 takes the last image's shape):

  t2i      3 steps, the scheduler's terminal stretch
  turbo    4 steps with shift_terminal None (the few-step LoRAs' schedule)
  fixed    the pipeline's sample_sigmas (Qwen-Image-2.1-Turbo's eight)
  fp8      turbo with the block weights cast as `light convert` does
  comfy    turbo with comfy-fp8.safetensors' values
  edit1    turbo with ref1, output_resolution 256
  edit2    turbo with ref1 and ref2, true_cfg_scale 2.5 and a negative prompt

<case>.x are the final latents, <case>.image the image. "drift" in ref.json is
how far the transformer cast to BF16 moves each of them, with the timestep at
F32 as Light has it (diffusers rounds it to BF16 too, which moves them more);
for edit2.embeds (the text states), the text encoder and vision tower at BF16.
"""
import json, os, shutil, sys
import numpy as np
import torch
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor

td = sys.argv[1]
out = os.path.join(td, "qwenimage21-tiny")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(out)
PROMPT, NEG = "a red cube on a blue table, studio light", "blurry"
TURBO = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
H, W, Z = 64, 96, 8

tr = QwenImage21Transformer2DModel(patch_size=1, in_channels=Z, out_channels=Z, num_layers=2, attention_head_dim=64,
                                   num_attention_heads=2, context_in_dim=16, mlp_ratio=1, axes_dims_rope=(8, 28, 28),
                                   causal_condition=True).eval()
g = torch.Generator().manual_seed(201)
with torch.no_grad():
    for name, p in tr.named_parameters():
        r = torch.randn(p.shape, generator=g)
        p.copy_(0.2 * r + (0 if "text_norm" in name else 1) if "norm_" in name.split(".")[-2] or "text_norm" in name else 0.07 * r)
tdir = os.path.join(out, "transformer")
tr.to(torch.bfloat16).save_pretrained(tdir)
load_tr = lambda: QwenImage21Transformer2DModel.from_pretrained(tdir, torch_dtype=torch.float32).eval()


def e4m3(w):
    s = torch.tensor(max(w.abs().max().item(), 1e-12) / 448.0, dtype=torch.float32)
    c = (w.float() / s).to(torch.float8_e4m3fn)
    return c, s, c.float() * s


# ---- ComfyUI's layout ----
sd = load_file(os.path.join(tdir, "diffusion_pytorch_model.safetensors"))
KEEP16 = ("img_in.", "proj_out.", "time_text_embed.timestep_embedder.linear_1.")
fused = {}
for k, v in sd.items():
    if k.endswith("img_mlp.gate_layer.weight"):
        fused[k.replace("gate_layer", "gate_up")] = torch.cat([v, sd[k.replace("gate_layer", "proj")]], 0)
    elif not k.endswith("img_mlp.proj.weight"):
        fused[k] = v
comfy, values = {}, {}
for k, v in fused.items():
    if v.dim() != 2 or k.startswith(KEEP16):
        comfy[k] = v
        continue
    c, s, f = e4m3(v)
    base = k[: -len(".weight")]
    comfy[k], comfy[base + ".weight_scale"] = c, s
    comfy[base + ".comfy_quant"] = torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8)
    if base.endswith("gate_up"):
        n = f.shape[0] // 2
        values[base.replace("gate_up", "gate_layer") + ".weight"], values[base.replace("gate_up", "proj") + ".weight"] = f[:n], f[n:]
    else:
        values[k] = f
save_file({k: v.contiguous() for k, v in comfy.items()}, os.path.join(out, "comfy-fp8.safetensors"))


def with_values(vals):
    t = load_tr()
    ps = dict(t.named_parameters())
    with torch.no_grad():
        for k, v in vals.items():
            ps[k].copy_(v)
    return t


light8 = {k: e4m3(v)[2] for k, v in sd.items() if k.startswith("transformer_blocks.") and v.dim() == 2}

# ---- condition images ----
yy, xx = np.mgrid[0:70, 0:100]
a = np.clip(xx * 3, 0, 255)
Image.fromarray(np.stack([xx * 2, yy * 3, ((xx // 9 + yy // 7) % 2) * 255, a], -1).astype(np.uint8), "RGBA").save(os.path.join(out, "ref1.png"))
yy, xx = np.mgrid[0:90, 0:80]
Image.fromarray(np.stack([255 - xx * 3, (xx * yy) % 251, yy * 2], -1).astype(np.uint8), "RGB").save(os.path.join(out, "ref2.png"))
ref1, ref2 = Image.open(os.path.join(out, "ref1.png")), Image.open(os.path.join(out, "ref2.png"))

pipe = QwenImage21Pipeline.from_pretrained(os.path.join(td, "qwenimage21-tiny-pipe"), transformer=load_tr(), torch_dtype=torch.float32,
                                           processor=AutoProcessor.from_pretrained("Qwen/Qwen-Image-2.1", subfolder="processor"))
pipe.set_progress_bar_config(disable=True)
base_sched = pipe.scheduler.config
ref, drift = {}, {}
noise = {n: torch.randn(1, n, Z, generator=torch.Generator().manual_seed(202)) for n in (H // 16 * (W // 16), 16 * 16)}
for n, v in noise.items():
    ref[f"noise{n}"] = v


def bf16_transformer(t):
    """t computed at BF16, with F32 inputs and outputs."""
    t = t.to(torch.bfloat16)
    fwd, emb, now = t.forward, t.time_text_embed.forward, {}
    t.time_text_embed.forward = lambda timestep, x: emb(torch.cat([now["t"], timestep.new_zeros(1).float()]), x)

    def forward(hidden_states, encoder_hidden_states, timestep, **kw):
        now["t"] = timestep.float()
        o = fwd(hidden_states=hidden_states.to(torch.bfloat16), encoder_hidden_states=encoder_hidden_states.to(torch.bfloat16),
                timestep=timestep, **kw)
        return (o[0].float(),)

    t.forward = forward
    return t


def run(name, t, sched=None, keep_image=True, **kw):
    res = []
    for half in (False, True):
        pipe.transformer = bf16_transformer(t()) if half else t()
        pipe.scheduler = type(pipe.scheduler).from_config(base_sched, **(sched or {}))
        last = {}

        def cb(_, i, ts, c):
            last["x"] = c["latents"].clone()
            return {}

        n = 16 * 16 if name == "edit2" else H // 16 * (W // 16)
        im = pipe(prompt=PROMPT, latents=noise[n], output_type="pt", callback_on_step_end=cb, **kw).images
        res.append((last["x"].float(), im.float()))
    (x, im), (x16, im16) = res
    ref[name + ".x"], ref[name + ".sigmas"] = x, pipe.scheduler.sigmas.clone().float()
    if keep_image:
        ref[name + ".image"] = im
    drift[name] = [(x - x16).abs().max().item(), (im - im16).abs().max().item()]
    print(f"{name}: image {tuple(im.shape)}, latents max {x.abs().max():.3f}, image std {im.std():.3f}; BF16 drift {drift[name][0]:.3g}, {drift[name][1]:.3g}")


size = dict(height=H, width=W)
none = dict(shift_terminal=None)
run("t2i", load_tr, num_inference_steps=3, **size)
run("turbo", load_tr, none, num_inference_steps=4, **size)
pipe.register_to_config(sample_sigmas=TURBO)
run("fixed", load_tr, num_inference_steps=40, **size)
pipe.register_to_config(sample_sigmas=None)
run("fp8", lambda: with_values(light8), none, num_inference_steps=4, **size)
run("comfy", lambda: with_values(values), none, num_inference_steps=4, **size)
run("edit1", load_tr, none, num_inference_steps=4, image=ref1, output_resolution=256, **size)
run("edit2", load_tr, none, False, num_inference_steps=4, image=[ref1, ref2], output_resolution=256, negative_prompt=NEG, true_cfg_scale=2.5)

# What the edits are made of.
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

with torch.no_grad():
    ims = []
    for i, im in enumerate((ref1, ref2)):
        im = im.convert("RGBA")
        w, h, _ = calculate_dimensions(256 * 256, im.size[0] / im.size[1])
        ims.append(pipe.image_processor.resize(im, width=w, height=h))
        ref[f"cond{i + 1}.rgba"] = torch.from_numpy(np.array(ims[-1]).copy())[::8, ::8].contiguous()  # every eighth row and column
        ref[f"cond{i + 1}.z"] = pipe._encode_vae_image(pipe.image_processor.preprocess(im, width=w, height=h).unsqueeze(2), None)[:, :, 0]
    e, _, pads = pipe._get_qwen_prompt_embeds(PROMPT, ims, "cpu")
    ref["edit2.embeds"], ref["edit2.pads"] = e, pads.to(torch.uint8)
    pipe.text_encoder.to(torch.bfloat16)
    e16 = pipe._get_qwen_prompt_embeds(PROMPT, ims, "cpu")[0].float()
    drift["edit2.embeds"] = [(e - e16).abs().max().item(), 0]
    print(f"edit2 text states: max {e.abs().max():.3f}, BF16 drift {drift['edit2.embeds'][0]:.3g}")

json.dump({"prompt": PROMPT, "negative": NEG, "height": H, "width": W, "true_cfg": 2.5, "resolution": 256, "sample_sigmas": TURBO,
           "comfy_fp8": sum(1 for v in comfy.values() if v.dtype == torch.float8_e4m3fn), "light_fp8": len(light8), "drift": drift},
          open(os.path.join(out, "ref.json"), "w"), indent=1)
save_file({k: v.contiguous().clone() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
print("fixture bytes", sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs))

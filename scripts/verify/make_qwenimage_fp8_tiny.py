#!/usr/bin/env python3
"""Tiny scaled-FP8 Qwen-Image transformers and their diffusers reference, for
models/qwenimage_fp8_test.go.

    python scripts/verify/make_qwenimage_fp8_tiny.py models/testdata

Quantizes models/testdata/qwenimage-tiny (scripts/verify/ref_qwenimage_tiny.py)
into the two scaled-FP8 layouts published for Qwen-Image-Edit, one
.safetensors file each, in diffusers' names:

  lightx2v.safetensors: lightx2v's "fp8_e4m3fn_scaled"
    (lightx2v/Qwen-Image-Edit-2511-Lightning/qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors):
    the 2-D weights inside transformer_blocks F8_E4M3 with a per-output-row
    BF16 <name>.weight_scale of shape (rows, 1), W = codes * scale[row];
    everything else (img_in, txt_in, time embedder, norm_out, proj_out,
    biases, norms) BF16.
  comfy.safetensors: ComfyUI's scaled FP8 (lightx2v/Qwen-Image-Lightning/
    Qwen-Image-Edit-2509/qwen_image_edit_2509_fp8_e4m3fn_scaled.safetensors):
    every 2-D weight F8_E4M3 with a per-tensor BF16 <name>.scale_weight of
    shape (), W = codes * scale, a scaled_fp8 marker (F8_E4M3, (2,)), the
    rest BF16.

Both scales multiply (amax / 448, rounded to BF16). The reference runs
diffusers' QwenImageTransformer2DModel in F32 on the dequantized weights
(codes widened times the BF16 scale, BF16 tensors widened) on
qwenimage-tiny.json's inputs, without and with zero_cond_t; it writes
qwenimage-fp8-tiny/ref.json.
"""
import json, os, sys

import torch
from diffusers import QwenImageTransformer2DModel
from safetensors.torch import load_file, save_file

td = sys.argv[1]
src = os.path.join(td, "qwenimage-tiny")
out = os.path.join(td, "qwenimage-fp8-tiny")
os.makedirs(out, exist_ok=True)
sd = load_file(os.path.join(src, "diffusion_pytorch_model.safetensors"))
F8 = torch.float8_e4m3fn


def quant(w, per_row):
    w = w.float()
    amax = w.abs().amax(dim=1, keepdim=True) if per_row else w.abs().max()
    scale = (amax.clamp(min=1e-12) / 448).to(torch.bfloat16)
    codes = (w / scale.float()).clamp(-448, 448).to(F8)
    return codes, scale


def layouts():
    lx, cf = {}, {"scaled_fp8": torch.zeros(2, dtype=F8)}
    lxd, cfd = {}, {}  # dequantized F32
    for k, v in sd.items():
        base = k[: -len(".weight")]
        if v.dim() == 2 and k.endswith(".weight"):
            if k.startswith("transformer_blocks."):
                c, s = quant(v, True)
                lx[k], lx[base + ".weight_scale"] = c, s
                lxd[k] = c.float() * s.float()
            else:
                lx[k] = v.to(torch.bfloat16)
                lxd[k] = lx[k].float()
            c, s = quant(v, False)
            cf[k], cf[base + ".scale_weight"] = c, s.reshape(())
            cfd[k] = c.float() * s.float()
        else:
            lx[k] = cf[k] = v.to(torch.bfloat16)
            lxd[k] = cfd[k] = lx[k].float()
    return {"lightx2v": (lx, lxd), "comfy": (cf, cfd)}


inp = json.load(open(os.path.join(td, "qwenimage-tiny.json")))
shapes = [tuple(s) for s in inp["shapes"]]
L = inp["text_len"]
x = torch.tensor(inp["image"]).reshape(1, -1, 16)
txt = torch.tensor(inp["text"]).reshape(1, L, 24)
t = inp["timestep"]
cfg = json.load(open(os.path.join(src, "config.json")))
cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
ref = {}
for name, (q, deq) in layouts().items():
    save_file({k: v.contiguous() for k, v in q.items()}, os.path.join(out, name + ".safetensors"))
    m = QwenImageTransformer2DModel(**cfg).eval()
    m.load_state_dict(deq, strict=True)
    for zero in (False, True):
        m.zero_cond_t = zero
        for b in m.transformer_blocks:
            b.zero_cond_t = zero
        with torch.no_grad():
            v = m(hidden_states=x, encoder_hidden_states=txt, encoder_hidden_states_mask=torch.ones(1, L),
                  timestep=torch.tensor([t]), img_shapes=[shapes], return_dict=False)[0]
        ref[name + ("_zero_cond" if zero else "")] = r(v)
        print(name, "zero_cond_t", zero, tuple(v.shape), v.abs().mean().item())
json.dump(ref, open(os.path.join(out, "ref.json"), "w"))

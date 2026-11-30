#!/usr/bin/env python3
"""diffusers on the FP8-dequantized tiny transformers (codes * weight_scale,
F32) for models/fp8_keep_test.go: the same inputs as the F32 references
(models/testdata/flux3-tiny/ref.json, models/testdata/refs/zimage-tiny.json),
the weights from make_flux3_fp8_real.py / make_zimage_fp8_real.py's folders.

    python -I scripts/verify/ref_fp8_tiny.py   (from the repo root)
"""
import json
import torch
from safetensors.torch import load_file
from diffusers import Flux3Transformer2DModel, ZImageTransformer2DModel

T = "models/testdata/"


def dequant(m, fp8_dir):
    sd = load_file(fp8_dir + "/diffusion_pytorch_model.safetensors")
    out = {}
    for k, t in sd.items():
        if k.endswith(".weight_scale"):
            continue
        if t.dtype == torch.float8_e4m3fn:
            s = sd.get(k[: -len(".weight")] + ".weight_scale")
            t = t.float() * (s.float() if s is not None else 1.0)
        out[k] = t.float()
    m.load_state_dict(out, strict=True)
    return m


f = lambda t: t.flatten().tolist()
m = dequant(Flux3Transformer2DModel.from_pretrained(T + "flux3-tiny/transformer").eval(), T + "flux3-tiny-fp8")
r = json.load(open(T + "flux3-tiny/ref.json"))
t = lambda k, *s: torch.tensor(r[k], dtype=torch.float32).reshape(*s)
img, txt, cond = t("img", 1, r["si"], 8), t("txt", 1, r["st"], 24), t("cond", 1, r["sc"], 8)
kw = dict(hidden_states=img, encoder_hidden_states=txt, timestep=torch.tensor([r["timestep"]]),
          img_ids=t("img_ids", r["si"], 4), txt_ids=t("txt_ids", r["st"], 4), target_timestep=torch.tensor([r["target"]]))
with torch.no_grad():
    t2i = m(**kw).sample
    edit = m(**kw, image_cond_hidden_states=cond, image_cond_ids=t("cond_ids", r["sc"], 4)).sample
json.dump({"t2i": f(t2i), "edit": f(edit)}, open(T + "flux3-tiny-fp8/ref.json", "w"))
print("flux3 fp8 t2i max", t2i.abs().max().item())

m = dequant(ZImageTransformer2DModel.from_pretrained(T + "zimage-tiny").eval(), T + "zimage-tiny-fp8")
r = json.load(open(T + "refs/zimage-tiny.json"))
lat = torch.tensor(r["latents"]).reshape(*r["latents_shape"]).unsqueeze(1)
cap = torch.tensor(r["caption"]).reshape(*r["caption_shape"])
with torch.no_grad():
    y = m([lat], torch.tensor([r["t"]]), [cap], return_dict=False)[0][0]
json.dump({"out": f(y)}, open(T + "refs/zimage-tiny-fp8.json", "w"))
print("zimage fp8 out max", y.abs().max().item())

#!/usr/bin/env python3
"""Tiny RMBG-2.0 reference (briaai/RMBG-2.0's birefnet.py, CPU, F32) for
models/birefnet_test.go.

    python -I scripts/verify/ref_rmbg2.py <birefnet.py> <birefnet.safetensors> <out.json>

<birefnet.py> is RMBG-2.0's remote code (the gated briaai/RMBG-2.0 repo, or
the same file on github.com/Bria-AI/RMBG-2.0, branch dev); the weights are
the tiny BiRefNet of scripts/verify/ref_birefnet.py
(models/testdata/birefnet-tiny/birefnet.safetensors): RMBG-2.0 is that
network with the same parameter names, so the module is shrunk the same
way (each substitution checked to apply):

  Swin    embed_dim 192 -> 16, heads [6, 12, 24, 48] -> [1, 2, 4, 8],
          window 12 -> 4, depths [2, 2, 18, 2] -> [2, 2, 2, 2]
  lateral channels (1536, 768, 384, 192) -> (128, 64, 32, 16) (doubled by
          mul_scl_ipt='cat' to (256, 128, 64, 32))
  ASPP inter 256 -> 32; decoder blocks and input blocks inter 64 -> 16

What differs from ZhengPeng7/BiRefNet's current code is the order of the
image patches the decoder concatenates (Decoder.get_patches_batch: column
by column, then row by row, each patch's channels together), and the
pipeline of RMBG-2.0's model card: torchvision Resize to 1024 x 1024 (PIL
bilinear), ToTensor, ImageNet Normalize; the sigmoid of the last output to
an 8-bit PIL image (x 255, truncated) resized back to the image's size
(PIL's default bicubic). timm and kornia are only imported for training
helpers, so they are stubbed. Records:

  forward     the sigmoid map for a 64 x 128 input
  remove_bg   that pipeline with the size set to 64 x 128 on a 37 x 50 RGB
              image: the uint8 alpha
"""
import json, re, sys, types

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms

src_path, weights, out_json = sys.argv[1], sys.argv[2], sys.argv[3]


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()

    def forward(self, x):
        return x


layers = types.ModuleType("timm.models.layers")
layers.DropPath = DropPath
layers.to_2tuple = lambda x: x if isinstance(x, tuple) else (x, x)
layers.trunc_normal_ = nn.init.trunc_normal_
registry = types.ModuleType("timm.models.registry")
registry.register_model = lambda f: f
filters = types.ModuleType("kornia.filters")
filters.laplacian = None
for name, mod in {"timm": types.ModuleType("timm"), "timm.models": types.ModuleType("timm.models"),
                  "timm.models.layers": layers, "timm.models.registry": registry,
                  "kornia": types.ModuleType("kornia"), "kornia.filters": filters}.items():
    sys.modules[name] = mod

src = open(src_path, encoding="utf-8").read()
subs = [
    ("from transformers import PretrainedConfig", "PretrainedConfig = object", 1),
    ("from transformers import PreTrainedModel", "PreTrainedModel = nn.Module", 1),
    ("from .BiRefNet_config import BiRefNetConfig", "class BiRefNetConfig:\n    bb_pretrained = False", 1),
    ("super(BiRefNet, self).__init__(config)", "super(BiRefNet, self).__init__()", 1),
    ("SwinTransformer(embed_dim=192, depths=[2, 2, 18, 2], num_heads=[6, 12, 24, 48], window_size=12)",
     "SwinTransformer(embed_dim=16, depths=[2, 2, 2, 2], num_heads=[1, 2, 4, 8], window_size=4)", 1),
    ("'swin_v1_l': [1536, 768, 384, 192]", "'swin_v1_l': [128, 64, 32, 16]", 3),
    ("256 // self.down_scale", "32 // self.down_scale", 2),
    ("if config.dec_channels_inter == 'adap' else 64", "if config.dec_channels_inter == 'adap' else 16", 3),
    ("ic = 64", "ic = 16", 1),
]
for old, new, n in subs:
    got = src.count(old)
    assert got == n, (old, got, n)
    src = src.replace(old, new)
mod = {"__name__": "rmbg2_tiny"}
exec(compile(src, "rmbg2_tiny.py", "exec"), mod)

torch.manual_seed(0)
model = mod["BiRefNet"]()
sd = {k: v.float() if v.is_floating_point() else v for k, v in load_file(weights).items()}
own = model.state_dict()
extra = set(sd) - set(own)
assert not extra, sorted(extra)[:5]
for k in own:
    if k not in sd:
        # Only heads the last output does not use (multi-scale supervision,
        # gdt predictions) and the Swin index buffers are not in the file.
        assert re.search(r"conv_ms_spvn|gdt_convs_pred|relative_position_index", k), k
    elif sd[k].shape != own[k].shape:
        raise SystemExit(f"{k}: file {tuple(sd[k].shape)}, module {tuple(own[k].shape)}")
model.load_state_dict(sd, strict=False)
model = model.float().eval()

g = torch.Generator().manual_seed(1)
x = torch.randn(1, 3, 64, 128, generator=g)
with torch.no_grad():
    y = model(x)[-1].sigmoid()
print("forward: mean %.4f min %.4f max %.4f" % (y.mean(), y.min(), y.max()))

rgb = (torch.rand(37, 50, 3, generator=g) * 255).to(torch.uint8).numpy()
image = Image.fromarray(rgb, "RGB")
preprocess = transforms.Compose([
    transforms.Resize((64, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
with torch.no_grad():
    pred = model(preprocess(image).unsqueeze(0))[-1].sigmoid()[0].squeeze()
alpha = np.array(transforms.ToPILImage()(pred).resize(image.size))
print("remove_bg alpha: mean %.1f min %d max %d" % (alpha.mean(), alpha.min(), alpha.max()))

json.dump({
    "input": x.flatten().tolist(), "input_shape": list(x.shape),
    "forward": y.flatten().tolist(),
    "rgb": rgb.flatten().tolist(), "rgb_shape": list(rgb.shape),
    "alpha": alpha.flatten().tolist(),
}, open(out_json, "w"))
print("wrote", out_json)

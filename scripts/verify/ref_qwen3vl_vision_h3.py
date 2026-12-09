#!/usr/bin/env python3
"""MiniMax-H3's Qwen3-VL-32B vision tower alone on its real weights
(transformers' Qwen3VLVisionModel, F32, TF32 off) for
models/qwen35_vision_h3_real_test.go.

    python -I scripts/verify/ref_qwen3vl_vision_h3.py <vision_dir> <in.safetensors> <out.safetensors>

<vision_dir> holds text_encoder/config.json and the shard with the
model.visual.* tensors (model-00014-of-00014.safetensors, 3.3 GB);
<in.safetensors> has pixel_values (N, 1536) and grid (1, 3) as the H3
processor makes them. Writes the merged image features, the deepstack
features (deep0..2) and the inputs, and prints how far the same tower at
BF16 lands from F32 (features_bf16 is saved too).
"""
import glob, json, os, sys

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

vdir, inp, out = sys.argv[1:4]
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = AutoConfig.from_pretrained(vdir)
m = Qwen3VLVisionModel._from_config(cfg.vision_config, torch_dtype=torch.float32)
sd = {}
for f in glob.glob(os.path.join(vdir, "*.safetensors")):
    for k, v in load_file(f).items():
        if k.startswith("model.visual."):
            sd[k[len("model.visual."):]] = v.float()
missing, unexpected = m.load_state_dict(sd, strict=False)
print("missing", missing[:5], "unexpected", unexpected[:5])
m = m.to(dev).eval()
x = load_file(inp)
with torch.no_grad():
    o = m(x["pixel_values"].float().to(dev), grid_thw=x["grid"].to(dev))
res = {"pixel_values": x["pixel_values"].float().contiguous(), "grid": x["grid"].long(),
       "features": o.pooler_output.float().cpu().contiguous()}
for i, d in enumerate(o.deepstack_features):
    res[f"deep{i}"] = d.float().cpu().contiguous()
# The same tower at BF16, as the conditioner runs it inside diffusers:
# how far BF16 alone moves the features.
mb = m.to(torch.bfloat16)
with torch.no_grad():
    ob = mb(x["pixel_values"].to(dev, torch.bfloat16), grid_thw=x["grid"].to(dev))
def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).pow(2).sum().sqrt() / b.pow(2).sum().sqrt())
print("bf16 vs f32: features", rel(ob.pooler_output, res["features"]),
      "deep", [rel(d, res[f"deep{i}"]) for i, d in enumerate(ob.deepstack_features)])
res["features_bf16"] = ob.pooler_output.float().cpu().contiguous()
print({k: tuple(v.shape) for k, v in res.items()}, "transformers", __import__("transformers").__version__)
save_file(res, out)

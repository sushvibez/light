#!/usr/bin/env python3
"""Tiny random Depth-Anything references (transformers
DepthAnythingForDepthEstimation with a DINOv2 backbone, CPU, F32) for
models/depth_anything_test.go: a relative and a metric model, seeded and
saved with save_pretrained (plus a 32-pixel DPT processor), run on pixels at
a non-square size (interpolated positions) and end to end on a PNG through
the processor and post_process_depth_estimation.

    python scripts/verify/ref_depth_anything.py models/testdata/depth-tiny
"""
import json, os, sys

import torch
from PIL import Image
from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config, DPTImageProcessor

out = sys.argv[1]
r = lambda t: [round(v, 7) for v in t.detach().flatten().tolist()]
img_path = os.path.join(os.path.dirname(out.rstrip("/\\")), "vision-pre", "a.png")
ref = {}
for name, kind in (("relative", "relative"), ("metric", "metric")):
    torch.manual_seed(21 if kind == "relative" else 22)
    bb = Dinov2Config(hidden_size=32, num_hidden_layers=4, num_attention_heads=4, mlp_ratio=2, image_size=32,
                      patch_size=8, out_indices=[1, 2, 3, 4], reshape_hidden_states=False, apply_layernorm=True)
    cfg = DepthAnythingConfig(backbone_config=bb, patch_size=8, reassemble_hidden_size=32,
                              neck_hidden_sizes=[8, 12, 16, 24], fusion_hidden_size=16, head_hidden_size=8,
                              depth_estimation_type=kind, max_depth=1 if kind == "relative" else 20)
    m = DepthAnythingForDepthEstimation(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lambda1" in n:
                p.copy_(0.5 + 0.2 * torch.randn_like(p))
            elif "norm" in n and n.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.normal_(0, 0.15)
    d = os.path.join(out, name)
    m.save_pretrained(d, safe_serialization=True)
    proc = DPTImageProcessor(size={"height": 32, "width": 32}, keep_aspect_ratio=True, ensure_multiple_of=8,
                             image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225], resample=3)
    proc.save_pretrained(d)
    m = DepthAnythingForDepthEstimation.from_pretrained(d).eval()
    torch.manual_seed(2)
    px = torch.randn(1, 3, 40, 56)
    with torch.no_grad():
        depth = m(pixel_values=px).predicted_depth
    img = Image.open(img_path).convert("RGB")
    inp = proc(images=img, return_tensors="pt")
    with torch.no_grad():
        o = m(**inp)
    post = proc.post_process_depth_estimation(o, target_sizes=[(img.height, img.width)])[0]["predicted_depth"]
    ref[name] = {"pixels": r(px), "shape": [1, 3, 40, 56], "depth": r(depth), "depth_shape": list(depth.shape),
                 "image_depth": r(post), "image_shape": list(post.shape)}
    print(name, tuple(depth.shape), tuple(post.shape), float(depth.mean()))
json.dump(ref, open(os.path.join(out, "ref.json"), "w"))

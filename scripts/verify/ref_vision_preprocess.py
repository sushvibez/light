#!/usr/bin/env python3
"""Image-processor references for models/vision_image_test.go: transformers
5's default (torchvision) CLIP / SigLIP / DPT / SAM processors on two small
synthetic PNGs (one downscaled, one upscaled), at small sizes so the
fixture stays tiny, plus torch's bicubic F.interpolate (position tables)
and bilinear (SAM masks).

    python scripts/verify/ref_vision_preprocess.py models/testdata/vision-pre
"""
import json, os, sys

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor, DPTImageProcessor, SamImageProcessor, SiglipImageProcessor

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)
imgs = {}
for name, (w, h) in (("a", (61, 47)), ("b", (23, 37))):
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([128 + 100 * np.sin(xx / 5 + c) * np.cos(yy / 7 - c) for c in range(3)], -1)
    arr = np.clip(base + rng.normal(0, 30, base.shape), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(os.path.join(out, name + ".png"))
    imgs[name] = Image.open(os.path.join(out, name + ".png")).convert("RGB")

procs = {
    "clip": CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 30, "width": 32}),
    "siglip": SiglipImageProcessor(size={"height": 40, "width": 24}),
    "dpt": DPTImageProcessor(size={"height": 32, "width": 32}, keep_aspect_ratio=True, ensure_multiple_of=8,
                             image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225]),
    "sam": SamImageProcessor(size={"longest_edge": 48}, pad_size={"height": 48, "width": 48}),
}
ref = {}
for pn, p in procs.items():
    cfg = p.to_dict()
    ref[pn] = {"config": {k: cfg[k] for k in ("image_processor_type", "do_resize", "size", "resample", "do_center_crop",
                                               "crop_size", "do_rescale", "rescale_factor", "do_normalize", "image_mean",
                                               "image_std", "keep_aspect_ratio", "ensure_multiple_of", "do_pad", "pad_size")
                          if k in cfg}}
    for n, im in imgs.items():
        r = p(images=im, return_tensors="pt")
        px = r["pixel_values"][0]
        e = {"shape": list(px.shape), "pixels": px.flatten().tolist()}
        if "reshaped_input_sizes" in r:
            e["reshaped"] = [int(v) for v in r["reshaped_input_sizes"][0]]
        ref[pn][n] = e
    print(pn, {n: ref[pn][n]["shape"] for n in imgs})

torch.manual_seed(3)
x = torch.randn(3, 5, 5)
ref["bicubic"] = {"in": x.flatten().tolist(), "shape": [3, 5, 5], "out_hw": [7, 4],
                  "out": torch.nn.functional.interpolate(x[None], size=(7, 4), mode="bicubic",
                                                         align_corners=False)[0].flatten().tolist()}
json.dump(ref, open(os.path.join(out, "ref.json"), "w"))

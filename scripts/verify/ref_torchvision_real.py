"""References for real torchvision weights (TestTorchvisionRealMatchesTorchvision).

usage: python -I scripts/verify/ref_torchvision_real.py <weights dir> <out dir> [image]

For every .pth in <weights dir> named as download.pytorch.org names it
(resnet50-11ad3fa6.pth, vit_b_16-c867db91.pth, ...), finds the weights enum
whose URL ends in that name, builds the architecture with weights=None,
loads the file, runs the enum's transforms on the image (a uint8 tensor,
as torchvision.io.read_image gives it) and writes <out dir>/<file stem>.json
with the image, the preprocessed input and the logits. Then:

  LIGHT_TV_WEIGHTS=<weights dir> LIGHT_TV_REF=<out dir> go test ./models -run TestTorchvisionReal -v

The image defaults to models/testdata/vision-pre/a.png. Nothing is downloaded.
"""
import json
import os
import sys

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision import models as tvm


def find_enum(fname):
    for arch in tvm.list_models(module=tvm):
        try:
            enum = tvm.get_model_weights(arch)
        except (ValueError, KeyError):
            continue
        for w in enum:
            if w.url.rsplit("/", 1)[-1] == fname:
                return arch, w
    return None, None


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    wdir, odir = sys.argv[1], sys.argv[2]
    here = os.path.dirname(os.path.abspath(__file__))
    img_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "..", "..", "models", "testdata", "vision-pre", "a.png")
    rgb = np.asarray(Image.open(img_path).convert("RGB"))
    H, W = rgb.shape[:2]
    img = torch.from_numpy(rgb.copy()).permute(2, 0, 1).contiguous()
    os.makedirs(odir, exist_ok=True)
    for fname in sorted(os.listdir(wdir)):
        if not fname.endswith(".pth"):
            continue
        arch, w = find_enum(fname)
        if arch is None:
            print(f"{fname}: no weights enum has this file name, skipped")
            continue
        if w.meta.get("categories") is None:
            print(f"{fname}: {w} has no categories (a feature extractor), skipped")
            continue
        m = tvm.get_model(arch, weights=None)
        sd = torch.load(os.path.join(wdir, fname), map_location="cpu", weights_only=True)
        try:
            m.load_state_dict(sd)
        except RuntimeError:
            # SWAG ViTs: the position embedding fixes the image size.
            if arch.startswith("vit_"):
                size = w.transforms().crop_size[0]
                m = tvm.get_model(arch, weights=None, image_size=size)
                m.load_state_dict(sd)
            else:
                raise
        m.eval()
        x = w.transforms()(img).unsqueeze(0)
        with torch.no_grad():
            y = m(x)
        stem = fname[: -len(".pth")]
        out = {"Arch": arch, "File": fname, "Weights": str(w), "W": W, "H": H, "RGB": rgb.reshape(-1).tolist(),
               "Input": x.reshape(-1).tolist(), "Logits": y.reshape(-1).tolist()}
        with open(os.path.join(odir, stem + ".json"), "w") as f:
            json.dump(out, f)
        top = int(y.argmax())
        print(f"{fname}: {arch} {w} input {tuple(x.shape)} top-1 {top} {w.meta['categories'][top]!r}")
    print(f"torchvision {torchvision.__version__}, torch {torch.__version__}")


if __name__ == "__main__":
    main()

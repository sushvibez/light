"""References for real torchvision detection and segmentation weights
(TestTorchvisionDetRealMatchesTorchvision).

usage: python -I scripts/verify/ref_torchvision_det_real.py <weights dir> <out dir> [image]

For every .pth in <weights dir> named as download.pytorch.org names it
(maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth, deeplabv3_resnet50_coco-cd0a2569.pth,
...) whose architecture Light ports, builds the model with weights=None
(num_classes and the rest from the weights enum), loads the file and runs it
in eval on the image (read as a uint8 tensor, as torchvision.io.read_image):

  detection     model([image / 255]): <stem>.json with the boxes, labels,
                scores (and each Mask R-CNN mask's pixel count above 0.5)
  segmentation  the SemanticSegmentation preset, then result["out"]:
                <stem>.json and <stem>.npy (the logits, F32)

Then:

  LIGHT_TV_WEIGHTS=<weights dir> LIGHT_TV_DET_REF=<out dir> go test ./models -run TestTorchvisionDetReal -v

The image defaults to models/testdata/vision-pre/a.png. CPU, F32. Nothing is
downloaded.
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import models as tvm

PORTED = {"fasterrcnn_resnet50_fpn", "fasterrcnn_resnet50_fpn_v2", "maskrcnn_resnet50_fpn", "maskrcnn_resnet50_fpn_v2",
          "retinanet_resnet50_fpn", "retinanet_resnet50_fpn_v2", "fcos_resnet50_fpn", "fcn_resnet50", "fcn_resnet101",
          "keypointrcnn_resnet50_fpn", "fasterrcnn_mobilenet_v3_large_fpn", "fasterrcnn_mobilenet_v3_large_320_fpn",
          "ssd300_vgg16", "ssdlite320_mobilenet_v3_large",
          "deeplabv3_resnet50", "deeplabv3_resnet101", "deeplabv3_mobilenet_v3_large", "lraspp_mobilenet_v3_large"}


EPS0 = {"fasterrcnn_resnet50_fpn", "maskrcnn_resnet50_fpn", "retinanet_resnet50_fpn", "keypointrcnn_resnet50_fpn"}


def find_enum(fname):
    for mod, kind in ((tvm.detection, "detection"), (tvm.segmentation, "segmentation")):
        for arch in tvm.list_models(module=mod):
            for w in tvm.get_model_weights(arch):
                if w.url.rsplit("/", 1)[-1] == fname:
                    return arch, w, kind
    return None, None, None


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    wdir, odir = sys.argv[1], sys.argv[2]
    img_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "..", "..", "models",
                                                                  "testdata", "vision-pre", "a.png")
    os.makedirs(odir, exist_ok=True)
    img = torch.from_numpy(np.asarray(Image.open(img_path).convert("RGB")).copy()).permute(2, 0, 1).contiguous()
    for fname in sorted(os.listdir(wdir)):
        arch, w, kind = find_enum(fname)
        if arch not in PORTED:
            continue
        builder = tvm.get_model_builder(arch)
        kw = {"num_classes": len(w.meta["categories"])}
        if kind == "segmentation":
            kw["aux_loss"] = any(k.startswith("aux_classifier.") for k in torch.load(os.path.join(wdir, fname), map_location="cpu", weights_only=True))
        m = builder(weights=None, weights_backbone=None, **kw)
        m.load_state_dict(torch.load(os.path.join(wdir, fname), map_location="cpu", weights_only=True))
        if w.name == "COCO_V1" and arch in EPS0:
            # The builder's overwrite_eps(model, 0.0) on these weights (its
            # FrozenBatchNorm2d is a BatchNorm2d here, weights=None).
            for mod in m.backbone.body.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eps = 0.0
        m.eval()
        stem = fname[:-4]
        ref = {"arch": arch, "file": fname, "kind": kind, "image": os.path.abspath(img_path),
               "width": img.shape[2], "height": img.shape[1]}
        with torch.no_grad():
            if kind == "detection":
                o = m([img.float() / 255])[0]
                ref["boxes"] = o["boxes"].flatten().tolist()
                ref["labels"] = o["labels"].tolist()
                ref["scores"] = o["scores"].tolist()
                if "keypoints" in o:
                    ref["keypoints"] = o["keypoints"].flatten().tolist()
                if "masks" in o:
                    ref["mask_pixels"] = (o["masks"][:, 0] > 0.5).sum((1, 2)).tolist()
            else:
                x = w.transforms()(img)[None]
                y = m(x)["out"][0]
                ref["input_shape"] = list(x.shape)
                np.save(os.path.join(odir, stem + ".npy"), y.numpy().astype(np.float32))
        with open(os.path.join(odir, stem + ".json"), "w") as f:
            json.dump(ref, f)
        print(fname, arch, kind, "ok")


if __name__ == "__main__":
    main()

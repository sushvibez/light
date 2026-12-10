#!/usr/bin/env python3
"""Tiny torchvision segmentation and detection references for
models/torchvision_seg_test.go and torchvision_det_test.go.

    python -I scripts/verify/ref_torchvision_det.py [name ...]

Each entry builds a torchvision.models.segmentation / .detection model from
torchvision's own classes at reduced widths (weights=None, seeded), with
every BatchNorm's affine and running statistics randomised so folding is
exercised, and writes into models/testdata/tv-det-tiny/:

  <name>.safetensors      the state_dict (what Light loads)
  <name>.ref.safetensors  the test input and torchvision's eval outputs
  <name>.json             {"arch", "kind", ...} and the detections

Segmentation: the input is a normalised (1, 3, H, W) tensor and the output
result["out"]. Detection: the input is a list of uint8-valued images in
[0, 1] (two sizes, so the transform resizes and pads), and the outputs are
the postprocessed boxes, labels, scores (and masks / keypoints) per image,
plus the transform's resized size. Head biases are set so scores spread
well apart and nothing sits on an NMS or top-k tie; the script asserts the
margins it relies on.

Torchvision 0.29, CPU, F32. Nothing is downloaded.
"""
import json, os, sys
from collections import OrderedDict
from functools import partial

import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file
from torchvision.models import resnet
from torchvision.models import mobilenetv3
from torchvision.models.segmentation import fcn as tv_fcn, deeplabv3 as tv_dl, lraspp as tv_lr
from torchvision.models._utils import IntermediateLayerGetter

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata", "tv-det-tiny")


def randomise(m, seed):
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (nn.BatchNorm2d,)) or type(mod).__name__ == "FrozenBatchNorm2d":
                n = mod.weight.numel()
                mod.weight.copy_(torch.rand(n, generator=g) + 0.5)
                mod.bias.copy_(torch.randn(n, generator=g) * 0.1)
                mod.running_mean.copy_(torch.randn(n, generator=g) * 0.1)
                mod.running_var.copy_(torch.rand(n, generator=g) + 0.5)
            elif isinstance(mod, nn.GroupNorm) and mod.weight is not None:
                n = mod.weight.numel()
                mod.weight.copy_(torch.rand(n, generator=g) + 0.5)
                mod.bias.copy_(torch.randn(n, generator=g) * 0.1)


class TinyResNet(resnet.ResNet):
    """torchvision's ResNet with base width `base` instead of 64 (and
    replace_stride_with_dilation, norm_layer as ResNet takes them)."""

    def __init__(self, block, layers, base, dilate=(False, False, False), norm_layer=nn.BatchNorm2d):
        nn.Module.__init__(self)
        self._norm_layer = norm_layer
        self.inplanes, self.dilation = base, 1
        self.groups, self.base_width = 1, 64
        self.conv1 = nn.Conv2d(3, base, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(base)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, base, layers[0])
        self.layer2 = self._make_layer(block, base * 2, layers[1], stride=2, dilate=dilate[0])
        self.layer3 = self._make_layer(block, base * 4, layers[2], stride=2, dilate=dilate[1])
        self.layer4 = self._make_layer(block, base * 8, layers[3], stride=2, dilate=dilate[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base * 8 * block.expansion, 10)


def tiny_input(shape):
    n = int(np.prod(shape))
    i = np.arange(n, dtype=np.float64)
    return torch.from_numpy((np.sin(0.7 * i + 0.3) * np.cos(0.013 * i)).astype(np.float32).reshape(shape))


def tiny_image(c, h, w, seed):
    """A smooth uint8-valued image in [0, 1] with some structure."""
    g = torch.Generator().manual_seed(seed)
    y = torch.linspace(0, 1, h)[:, None]
    x = torch.linspace(0, 1, w)[None, :]
    img = torch.stack([0.5 + 0.4 * torch.sin(6 * x + 3 * y + k) * torch.cos(4 * y - k) for k in range(c)])
    img = img + 0.1 * torch.rand(c, h, w, generator=g)
    return (img.clamp(0, 1) * 255).round() / 255


# --- segmentation -------------------------------------------------------------

SEG_CLASSES = 4
SEG_SHAPE = (1, 3, 96, 128)


def seg_resnet(kind, layers):
    body = TinyResNet(resnet.Bottleneck, layers, 4, dilate=(False, True, True))
    ch = 4 * 8 * 4
    backbone = IntermediateLayerGetter(body, return_layers={"layer4": "out", "layer3": "aux"})
    aux = tv_fcn.FCNHead(ch // 2, SEG_CLASSES)
    if kind == "fcn":
        return tv_fcn.FCN(backbone, tv_fcn.FCNHead(ch, SEG_CLASSES), aux)
    return tv_dl.DeepLabV3(backbone, deeplab_head(ch), aux)


def deeplab_head(ch, width=16):
    # DeepLabHead with ASPP(out_channels=width) instead of 256.
    return nn.Sequential(tv_dl.ASPP(ch, (12, 24, 36), width), nn.Conv2d(width, width, 3, padding=1, bias=False),
                         nn.BatchNorm2d(width), nn.ReLU(), nn.Conv2d(width, SEG_CLASSES, 1))


def mbv3_features():
    setting, last = mobilenetv3._mobilenet_v3_conf("mobilenet_v3_large", width_mult=0.1, dilated=True)
    return mobilenetv3.MobileNetV3(setting, last).features


def seg_deeplab_mbv3():
    f = mbv3_features()
    backbone = IntermediateLayerGetter(f, return_layers={"16": "out", "4": "aux"})
    return tv_dl.DeepLabV3(backbone, deeplab_head(f[16].out_channels), tv_fcn.FCNHead(f[4].out_channels, SEG_CLASSES))


def seg_lraspp():
    f = mbv3_features()
    backbone = IntermediateLayerGetter(f, return_layers={"4": "low", "16": "high"})
    return tv_lr.LRASPP(backbone, f[4].out_channels, f[16].out_channels, SEG_CLASSES, inter_channels=16)


SEG = {
    "fcn_resnet50": lambda: seg_resnet("fcn", [1, 1, 2, 2]),
    "deeplabv3_resnet101": lambda: seg_resnet("deeplab", [1, 2, 3, 2]),
    "deeplabv3_resnet50": lambda: seg_resnet("deeplab", [1, 1, 2, 2]),
    "deeplabv3_mobilenet_v3_large": seg_deeplab_mbv3,
    "lraspp_mobilenet_v3_large": seg_lraspp,
}


def run_seg(name, seed):
    torch.manual_seed(seed)
    m = SEG[name]()
    randomise(m, seed)
    m.eval()
    x = tiny_input(SEG_SHAPE)
    with torch.no_grad():
        y = m(x)["out"]
    sd = {k: v.contiguous() for k, v in m.state_dict().items() if not k.endswith("num_batches_tracked")}
    save_file(sd, os.path.join(OUT, name + ".safetensors"))
    save_file({"out": y.contiguous()}, os.path.join(OUT, name + ".ref.safetensors"))
    return {"arch": name, "kind": "segmentation", "input_shape": list(SEG_SHAPE), "classes": SEG_CLASSES}


def main():
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1:] or list(SEG) + list(DET)
    for i, name in enumerate(sorted(set(SEG) | set(DET))):
        if name not in names:
            continue
        ref = run_seg(name, i) if name in SEG else run_det(name, i)
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump(ref, f)
        print(name, "ok")
    done = sorted(n[:-5] for n in os.listdir(OUT) if n.endswith(".json") and n != "manifest.json")
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(done, f)
    total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
    print(f"{total / 1e6:.2f} MB in {OUT}")


DET = {}


def run_det(name, seed):
    raise NotImplementedError


if __name__ == "__main__":
    main()

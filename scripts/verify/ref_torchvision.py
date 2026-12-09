#!/usr/bin/env python3
"""Tiny torchvision classifier references for models/torchvision_test.go.

    python -I scripts/verify/ref_torchvision.py [name ...]

Each entry builds a torchvision.models network with weights=None at a
reduced size (the families' own constructor arguments where they have them:
width_mult, alpha, stages_repeats, block settings, growth rate, ...; else the
torchvision module classes wired with fewer channels), seeds it, randomises
every BatchNorm's affine and running statistics (and ConvNeXt's layer
scales) so folding them is exercised, and writes into
models/testdata/torchvision-tiny/:

  <name>.pth    the state_dict as torch.save writes it (alexnet in the legacy
                non-zip format, as torchvision's own alexnet file)
  <name>.json   {"arch", "heads", "input_shape", "input", "logits"}: the
                eval-mode logits for a seeded input

and preprocess.json: ImageClassification (weights.transforms()) on a seeded
uint8 image as a tensor and as a PIL image, bilinear and bicubic.

Torchvision 0.29.2, CPU, F32. Nothing is downloaded.
"""
import json, os, sys

import numpy as np
import torch
from torch import nn
import torchvision
from torchvision import models as tvm
from torchvision.models import resnet

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata", "torchvision-tiny")
NUM_CLASSES = 10


def f8(v):
    """A float32 value as the shortest decimal that reads back exactly."""
    return float(np.format_float_positional(np.float32(v), unique=True, trim="-"))


def randomise(m, seed):
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
                n = mod.num_features
                mod.weight.copy_(torch.rand(n, generator=g) + 0.5)
                mod.bias.copy_(torch.randn(n, generator=g) * 0.1)
                mod.running_mean.copy_(torch.randn(n, generator=g) * 0.1)
                mod.running_var.copy_(torch.rand(n, generator=g) + 0.5)
            elif isinstance(mod, nn.LayerNorm) and mod.weight is not None:
                n = mod.weight.numel()
                mod.weight.copy_(torch.rand(n, generator=g).reshape(mod.weight.shape) + 0.5)
                mod.bias.copy_(torch.randn(n, generator=g).reshape(mod.bias.shape) * 0.1)
        for name, p in m.named_parameters():
            if "layer_scale" in name:
                p.copy_(torch.rand(p.shape, generator=g) * 0.5 + 0.5)


# --- reduced builders ---------------------------------------------------------

class TinyResNet(resnet.ResNet):
    """torchvision's ResNet with base width `base` instead of 64."""

    def __init__(self, block, layers, base, groups=1, width_per_group=64):
        nn.Module.__init__(self)
        self._norm_layer = nn.BatchNorm2d
        self.inplanes, self.dilation = base, 1
        self.groups, self.base_width = groups, width_per_group
        self.conv1 = nn.Conv2d(3, base, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, base, layers[0])
        self.layer2 = self._make_layer(block, base * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, base * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, base * 8, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base * 8 * block.expansion, NUM_CLASSES)


def tiny_vgg(cfg, bn):
    m = tvm.vgg.VGG(tvm.vgg.make_layers(cfg, batch_norm=bn), num_classes=NUM_CLASSES)
    c = [v for v in cfg if v != "M"][-1]
    m.classifier = nn.Sequential(nn.Linear(c * 49, 32), nn.ReLU(True), nn.Dropout(), nn.Linear(32, 24), nn.ReLU(True),
                                 nn.Dropout(), nn.Linear(24, NUM_CLASSES))
    return m


def tiny_alexnet():
    m = tvm.AlexNet(num_classes=NUM_CLASSES)
    f = m.features
    f[0], f[3], f[6] = nn.Conv2d(3, 8, 11, 4, 2), nn.Conv2d(8, 16, 5, padding=2), nn.Conv2d(16, 24, 3, padding=1)
    f[8], f[10] = nn.Conv2d(24, 16, 3, padding=1), nn.Conv2d(16, 16, 3, padding=1)
    c = m.classifier
    c[1], c[4], c[6] = nn.Linear(16 * 36, 32), nn.Linear(32, 24), nn.Linear(24, NUM_CLASSES)
    return m


# name: (arch, builder, input shape)
CASES = {
    "resnet18": ("resnet18", lambda: TinyResNet(resnet.BasicBlock, [1, 1, 1, 1], 8), (2, 3, 40, 48)),
    "resnext50": ("resnext50_32x4d", lambda: TinyResNet(resnet.Bottleneck, [1, 2, 1, 1], 8, groups=2, width_per_group=32),
                  (1, 3, 48, 40)),
    "vgg11": ("vgg11", lambda: tiny_vgg([8, "M", 16, "M", 16, 16, "M", 24, "M", 24, 24, "M"], False), (1, 3, 64, 64)),
    "vgg16_bn": ("vgg16_bn", lambda: tiny_vgg([8, 8, "M", 16, "M", 16, 16, "M", 24, "M", 24, "M"], True), (1, 3, 64, 96)),
    "alexnet": ("alexnet", tiny_alexnet, (1, 3, 96, 96)),
}

LEGACY = {"alexnet"}
HEADS = {}


def run(name):
    arch, build, shape = CASES[name]
    seed = sum(map(ord, name))
    torch.manual_seed(seed)
    m = build()
    randomise(m, seed)
    m.eval()
    g = torch.Generator().manual_seed(seed + 2)
    x = torch.randn(shape, generator=g)
    with torch.no_grad():
        y = m(x)
    if not isinstance(y, torch.Tensor):  # GoogLeNet / Inception outputs in eval are tensors; keep safe
        y = y[0]
    sd = {k: v for k, v in m.state_dict().items() if not k.endswith("num_batches_tracked")}
    path = os.path.join(OUT, name + ".pth")
    torch.save(sd, path, _use_new_zipfile_serialization=name not in LEGACY)
    ref = {"arch": arch, "heads": HEADS.get(name, 0), "input_shape": list(shape),
           "input": [f8(v) for v in x.flatten()], "logits": [f8(v) for v in y.flatten()]}
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(ref, f)
    n = sum(v.numel() for v in sd.values())
    print(f"{name:14s} {arch:20s} params {n:8d}  file {os.path.getsize(path) // 1024:5d} KB  "
          f"logits {tuple(y.shape)} max |y| {y.abs().max():.3g}")


def preprocess():
    from PIL import Image
    from torchvision.transforms._presets import ImageClassification
    from torchvision.transforms import InterpolationMode
    g = np.random.default_rng(7)
    out = []
    for (w, h) in [(29, 23), (20, 33)]:
        rgb = g.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        # smooth it a little so resampling differences are not all noise
        rgb = ((rgb.astype(np.int32) + np.roll(rgb, 1, axis=1) + np.roll(rgb, 1, axis=0)) // 3).astype(np.uint8)
        for interp in (InterpolationMode.BILINEAR, InterpolationMode.BICUBIC):
            for (crop, resize) in [(16, 20), (18, 18), (12, 11)]:
                t = ImageClassification(crop_size=crop, resize_size=resize, interpolation=interp,
                                        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
                ten = t(torch.from_numpy(rgb).permute(2, 0, 1).contiguous())
                pil = t(Image.fromarray(rgb))
                out.append({"w": w, "h": h, "rgb": rgb.flatten().tolist(), "bicubic": interp == InterpolationMode.BICUBIC,
                            "crop": crop, "resize": resize, "tensor": [f8(v) for v in ten.flatten()],
                            "pil": [f8(v) for v in pil.flatten()]})
    with open(os.path.join(OUT, "preprocess.json"), "w") as f:
        json.dump(out, f)
    print("preprocess", len(out), "cases")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1:] or list(CASES) + ["preprocess"]
    for n in names:
        if n == "preprocess":
            preprocess()
        else:
            run(n)
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(sorted(n for n in CASES if os.path.exists(os.path.join(OUT, n + ".json"))), f)
    total = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
    print(f"total {total / 1e6:.2f} MB, torchvision {torchvision.__version__}, torch {torch.__version__}")

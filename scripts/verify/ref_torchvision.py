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


def tiny_input(shape):
    """The test input, which the Go test rebuilds from the same formula:
    x[i] = float32(sin(0.7 i + 0.3) * cos(0.013 i)) in row-major order."""
    n = int(np.prod(shape))
    i = np.arange(n, dtype=np.float64)
    return torch.from_numpy((np.sin(0.7 * i + 0.3) * np.cos(0.013 * i)).astype(np.float32).reshape(shape))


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
        for mod in m.modules():  # zero-initialised heads (ViT) would hide everything
            if isinstance(mod, nn.Linear) and not mod.weight.any():
                mod.weight.normal_(0, 0.05, generator=g)
                if mod.bias is not None:
                    mod.bias.normal_(0, 0.05, generator=g)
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


def tiny_effnet_v2():
    from functools import partial
    from torchvision.models.efficientnet import FusedMBConvConfig as F, MBConvConfig as M
    setting = [F(1, 3, 1, 8, 8, 1), F(4, 3, 2, 8, 16, 2), F(4, 3, 2, 16, 16, 1), M(4, 3, 2, 16, 24, 2), M(6, 3, 1, 24, 24, 1),
               M(6, 3, 2, 24, 32, 1)]
    return tvm.EfficientNet(setting, dropout=0.2, num_classes=NUM_CLASSES, last_channel=64,
                            norm_layer=partial(nn.BatchNorm2d, eps=1e-3))


def tiny_effnet_b0():
    from torchvision.models.efficientnet import _efficientnet_conf
    setting, last = _efficientnet_conf("efficientnet_b0", width_mult=0.1, depth_mult=0.5)
    return tvm.EfficientNet(setting, dropout=0.2, num_classes=NUM_CLASSES, last_channel=last)


def tiny_mobilenet_v2():
    # width_mult < 1 keeps the 1280-wide last conv: narrow it too
    m = tvm.MobileNetV2(num_classes=NUM_CLASSES, width_mult=0.1)
    from torchvision.ops.misc import Conv2dNormActivation
    m.features[-1] = Conv2dNormActivation(m.features[-1][0].in_channels, 48, kernel_size=1, activation_layer=nn.ReLU6)
    m.classifier[1] = nn.Linear(48, NUM_CLASSES)
    return m


def tiny_mnasnet():
    m = tvm.MNASNet(alpha=0.1, num_classes=NUM_CLASSES)
    m.layers[14] = nn.Conv2d(m.layers[14].in_channels, 48, 1, bias=False)
    m.layers[15] = nn.BatchNorm2d(48)
    m.classifier[1] = nn.Linear(48, NUM_CLASSES)
    return m


def scaled_conv(f):
    """A BasicConv2d factory with every width divided by f (the 3 input
    channels kept): the Inception modules' concatenations stay consistent."""
    from torchvision.models.googlenet import BasicConv2d
    sc = lambda c: c if c == 3 else c // f
    return lambda i, o, **kw: BasicConv2d(sc(i), sc(o), **kw)


def tiny_googlenet():
    import importlib
    g = importlib.import_module("torchvision.models.googlenet")
    conv = scaled_conv(8)
    m = g.GoogLeNet(num_classes=NUM_CLASSES, aux_logits=False, transform_input=True, init_weights=True,
                    blocks=[conv, lambda *a: g.Inception(*a, conv_block=conv), g.InceptionAux])
    m.fc = nn.Linear(1024 // 8, NUM_CLASSES)
    return m


def tiny_inception3():
    import importlib
    I = importlib.import_module("torchvision.models.inception")
    conv = scaled_conv(16)
    w = lambda cls: (lambda *a, **k: cls(*a, conv_block=conv, **k))
    m = I.Inception3(num_classes=NUM_CLASSES, aux_logits=False, transform_input=True, init_weights=True,
                     inception_blocks=[conv, w(I.InceptionA), w(I.InceptionB), w(I.InceptionC), w(I.InceptionD),
                                       w(I.InceptionE), I.InceptionAux])
    m.fc = nn.Linear(2048 // 16, NUM_CLASSES)
    return m


def tiny_squeezenet(version):
    from torchvision.models.squeezenet import Fire
    m = tvm.SqueezeNet(version, num_classes=NUM_CLASSES)
    f, c = m.features, 3
    for i, mod in enumerate(f):
        if isinstance(mod, nn.Conv2d):
            f[i] = nn.Conv2d(3, 16, mod.kernel_size, mod.stride)
            c = 16
        elif isinstance(mod, Fire):
            sq, e = max(mod.squeeze.out_channels // 8, 2), mod.expand1x1.out_channels // 8
            f[i] = Fire(c, sq, e, e)
            c = 2 * e
    m.classifier[1] = nn.Conv2d(c, NUM_CLASSES, 1)
    with torch.no_grad():  # keep most outputs above the final ReLU
        m.classifier[1].bias.fill_(0.3)
    return m


def tiny_regnet(se):
    from torchvision.models.regnet import BlockParams
    p = BlockParams.from_init_params(depth=5, w_0=8, w_a=8.0, w_m=2.0, group_width=8, se_ratio=0.25 if se else None)
    return tvm.RegNet(p, num_classes=NUM_CLASSES)


def tiny_convnext():
    from torchvision.models.convnext import CNBlockConfig as C
    return tvm.ConvNeXt([C(8, 16, 1), C(16, 24, 1), C(24, 32, 2), C(32, None, 1)], num_classes=NUM_CLASSES)


def tiny_vit():
    return tvm.VisionTransformer(image_size=32, patch_size=8, num_layers=2, num_heads=2, hidden_dim=16, mlp_dim=32,
                                 num_classes=NUM_CLASSES)


def tiny_swin(v2):
    from torchvision.models import swin_transformer as S
    kw = dict(block=S.SwinTransformerBlockV2, downsample_layer=S.PatchMergingV2) if v2 else {}
    return S.SwinTransformer(patch_size=[4, 4], embed_dim=8, depths=[2, 2, 2, 1], num_heads=[1, 2, 2, 4], window_size=[4, 4],
                             num_classes=NUM_CLASSES, **kw)


def tiny_maxvit():
    return tvm.MaxVit(input_size=(64, 64), stem_channels=8, partition_size=2, block_channels=[8, 16, 16, 32],
                      block_layers=[1, 1, 2, 1], head_dim=4, stochastic_depth_prob=0.0, num_classes=NUM_CLASSES)


# name: (arch, builder, input shape)
CASES = {
    "resnet18": ("resnet18", lambda: TinyResNet(resnet.BasicBlock, [1, 1, 1, 1], 8), (2, 3, 40, 48)),
    "resnext50": ("resnext50_32x4d", lambda: TinyResNet(resnet.Bottleneck, [1, 2, 1, 1], 8, groups=2, width_per_group=32),
                  (1, 3, 48, 40)),
    "vgg11": ("vgg11", lambda: tiny_vgg([8, "M", 16, "M", 16, 16, "M", 24, "M", 24, 24, "M"], False), (1, 3, 64, 64)),
    "vgg16_bn": ("vgg16_bn", lambda: tiny_vgg([8, 8, "M", 16, "M", 16, 16, "M", 24, "M", 24, "M"], True), (1, 3, 64, 96)),
    "alexnet": ("alexnet", tiny_alexnet, (1, 3, 96, 96)),
    "densenet121": ("densenet121", lambda: tvm.DenseNet(growth_rate=4, block_config=(2, 3, 2, 2), num_init_features=8,
                                                        bn_size=2, num_classes=NUM_CLASSES), (1, 3, 64, 56)),
    "mobilenet_v2": ("mobilenet_v2", tiny_mobilenet_v2, (1, 3, 64, 64)),
    "mobilenet_v3_small": ("mobilenet_v3_small", lambda: tvm.mobilenet_v3_small(num_classes=NUM_CLASSES, width_mult=0.1),
                           (1, 3, 64, 64)),
    "mobilenet_v3_large": ("mobilenet_v3_large", lambda: tvm.mobilenet_v3_large(num_classes=NUM_CLASSES, width_mult=0.1),
                           (1, 3, 64, 64)),
    "efficientnet_b0": ("efficientnet_b0", tiny_effnet_b0, (1, 3, 64, 64)),
    "efficientnet_v2_s": ("efficientnet_v2_s", tiny_effnet_v2, (1, 3, 64, 64)),
    "mnasnet": ("mnasnet0_5", tiny_mnasnet, (1, 3, 64, 64)),
    "regnet_x": ("regnet_x_400mf", lambda: tiny_regnet(False), (1, 3, 64, 64)),
    "regnet_y": ("regnet_y_400mf", lambda: tiny_regnet(True), (2, 3, 48, 64)),
    "shufflenet_v2": ("shufflenet_v2_x0_5", lambda: tvm.ShuffleNetV2([2, 3, 2], [8, 16, 32, 48, 64], num_classes=NUM_CLASSES),
                      (1, 3, 64, 64)),
    "squeezenet1_0": ("squeezenet1_0", lambda: tiny_squeezenet("1_0"), (1, 3, 67, 71)),
    "squeezenet1_1": ("squeezenet1_1", lambda: tiny_squeezenet("1_1"), (1, 3, 64, 64)),
    "googlenet": ("googlenet", tiny_googlenet, (1, 3, 70, 64)),
    "inception_v3": ("inception_v3", tiny_inception3, (1, 3, 79, 83)),
    "convnext": ("convnext_tiny", tiny_convnext, (1, 3, 64, 64)),
    "vit": ("vit_b_16", tiny_vit, (2, 3, 32, 32)),
    "swin": ("swin_t", lambda: tiny_swin(False), (1, 3, 72, 64)),
    "swin_v2": ("swin_v2_t", lambda: tiny_swin(True), (1, 3, 72, 64)),
    "maxvit": ("maxvit_t", tiny_maxvit, (2, 3, 64, 64)),
}

# Checkpoints with DenseNet's older "norm.1" names, which torchvision's loader rewrites
OLD_DENSE_NAMES = {"densenet121"}

LEGACY = {"alexnet"}
HEADS = {"vit": 2}


def run(name):
    arch, build, shape = CASES[name]
    seed = sum(map(ord, name))
    torch.manual_seed(seed)
    m = build()
    randomise(m, seed)
    m.eval()
    x = tiny_input(shape)
    with torch.no_grad():
        y = m(x)
        # Bring tiny logits to about unit scale (the tolerance is relative
        # to max(1, |logit|)) by scaling the last linear.
        lins = [mod for mod in m.modules() if isinstance(mod, nn.Linear)]
        last = lins[-1] if lins else None
        s = 1 / max(float(y.abs().max()), 1e-6)
        if s > 2 and last is not None:
            last.weight.mul_(s)
            if last.bias is not None:
                last.bias.mul_(s)
            y = m(x)
    if not isinstance(y, torch.Tensor):  # GoogLeNet / Inception outputs in eval are tensors; keep safe
        y = y[0]
    sd = {k: v for k, v in m.state_dict().items() if not k.endswith("num_batches_tracked")}
    if name in OLD_DENSE_NAMES:
        import re
        sd = {re.sub(r"(denselayer\d+\.(?:norm|relu|conv))([12])\.", r"\1.\2.", k): v for k, v in sd.items()}
    path = os.path.join(OUT, name + ".pth")
    torch.save(sd, path, _use_new_zipfile_serialization=name not in LEGACY)
    ref = {"arch": arch, "heads": HEADS.get(name, 0), "input_shape": list(shape),
           "logits": [f8(v) for v in y.flatten()]}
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

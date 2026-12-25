#!/usr/bin/env python3
"""Tiny torchvision video classifier references for models/torchvision_video_test.go.

    python -I scripts/verify/ref_torchvision_video.py [name ... | preprocess]

Builds torchvision.models.video networks with weights=None at reduced widths
(VideoResNet from torchvision's own BasicBlock and Conv3DSimple /
Conv3DNoTemporal / Conv2Plus1D builders with stage widths 4..32 and one
block a stage; S3D from its own TemporalSeparableConv and
SepInceptionBlock3D with every width divided by 16; SwinTransformer3d at
width 4 with the release's window and with a smaller one, odd clip sizes;
MViT v1 / v2 with the builders' 16-block settings at width / 24 on a
4 x 64 x 64 clip), seeds them, randomises every BatchNorm3d, LayerNorm,
relative position table and position embedding, and writes into models/testdata/torchvision-video-tiny/:

  <name>.pth    the state_dict as torch.save writes it
  <name>.json   {"arch", "input_shape", "logits"}: eval logits for the
                input x[i] = float32(sin(0.7 i + 0.3) * cos(0.013 i))
  preprocess.json  VideoClassification on seeded uint8 frames (an upscale
                and a downscale, odd crops, shorter side resizes)

With names, only those models (or "preprocess") are rebuilt.

Torchvision 0.29.2, CPU, F32. Nothing is downloaded.
"""
import json, os, sys
from functools import partial

import numpy as np
import torch
from torch import nn
import importlib
vr = importlib.import_module("torchvision.models.video.resnet")
vs = importlib.import_module("torchvision.models.video.s3d")
vw = importlib.import_module("torchvision.models.video.swin_transformer")
vm = importlib.import_module("torchvision.models.video.mvit")
from torchvision.ops.misc import Conv3dNormActivation
from torchvision.transforms._presets import VideoClassification

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata", "torchvision-video-tiny")
NUM_CLASSES = 10


def f8(v):
    return float(np.format_float_positional(np.float32(v), unique=True, trim="-"))


def tiny_input(shape):
    n = int(np.prod(shape))
    i = np.arange(n, dtype=np.float64)
    return torch.from_numpy((np.sin(0.7 * i + 0.3) * np.cos(0.013 * i)).astype(np.float32).reshape(shape))


def randomise(m, seed):
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm3d):
                n = mod.num_features
                mod.weight.copy_(torch.rand(n, generator=g) + 0.5)
                mod.bias.copy_(torch.randn(n, generator=g) * 0.1)
                mod.running_mean.copy_(torch.randn(n, generator=g) * 0.1)
                mod.running_var.copy_(torch.rand(n, generator=g) + 0.5)
            elif isinstance(mod, nn.Linear):
                mod.weight.normal_(0, 0.2, generator=g)
                if mod.bias is not None:
                    mod.bias.normal_(0, 0.1, generator=g)
            elif isinstance(mod, nn.LayerNorm):
                n = mod.weight.numel()
                mod.weight.copy_(torch.rand(n, generator=g) + 0.5)
                mod.bias.copy_(torch.randn(n, generator=g) * 0.1)
            elif isinstance(mod, vw.ShiftedWindowAttention3d):
                mod.relative_position_bias_table.normal_(0, 0.5, generator=g)
            elif isinstance(mod, vm.MultiscaleAttention) and mod.rel_pos_h is not None:
                for t in (mod.rel_pos_h, mod.rel_pos_w, mod.rel_pos_t):
                    t.normal_(0, 0.5, generator=g)
            elif isinstance(mod, vm.PositionalEncoding):
                for t in mod.parameters():
                    t.normal_(0, 0.5, generator=g)


class TinyVideoResNet(vr.VideoResNet):
    """VideoResNet with stage widths w, 2w, 4w, 8w and a stem of w channels
    (R2Plus1dStem's 45 -> mid)."""

    def __init__(self, conv_makers, layers, r2plus1d, w=4, mid=3, block=vr.BasicBlock):
        nn.Module.__init__(self)
        self.inplanes = w
        if r2plus1d:
            self.stem = nn.Sequential(
                nn.Conv3d(3, mid, kernel_size=(1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
                nn.BatchNorm3d(mid), nn.ReLU(inplace=True),
                nn.Conv3d(mid, w, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0), bias=False),
                nn.BatchNorm3d(w), nn.ReLU(inplace=True))
        else:
            self.stem = nn.Sequential(
                nn.Conv3d(3, w, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
                nn.BatchNorm3d(w), nn.ReLU(inplace=True))
        self.layer1 = self._make_layer(block, conv_makers[0], w, layers[0], stride=1)
        self.layer2 = self._make_layer(block, conv_makers[1], 2 * w, layers[1], stride=2)
        self.layer3 = self._make_layer(block, conv_makers[2], 4 * w, layers[2], stride=2)
        self.layer4 = self._make_layer(block, conv_makers[3], 8 * w, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(8 * w * block.expansion, NUM_CLASSES)
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")


class TinyS3D(nn.Module):
    """S3D with every width divided by 16 (same features layout)."""

    def __init__(self):
        super().__init__()
        n = partial(nn.BatchNorm3d, eps=0.001, momentum=0.001)
        d = lambda *cs: [max(1, c // 16) for c in cs]
        I = lambda *cs: vs.SepInceptionBlock3D(*d(*cs), norm_layer=n)
        self.features = nn.Sequential(
            vs.TemporalSeparableConv(3, 4, 7, 2, 3, n),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            Conv3dNormActivation(4, 4, kernel_size=1, stride=1, norm_layer=n),
            vs.TemporalSeparableConv(4, 12, 3, 1, 1, n),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            I(192, 64, 96, 128, 16, 32, 32),
            I(256, 128, 128, 192, 32, 96, 64),
            nn.MaxPool3d(kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            I(480, 192, 96, 208, 16, 48, 64),
            I(512, 160, 112, 224, 24, 64, 64),
            I(512, 128, 128, 256, 24, 64, 64),
            I(512, 112, 144, 288, 32, 64, 64),
            I(528, 256, 160, 320, 32, 128, 128),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=(0, 0, 0)),
            I(832, 256, 160, 320, 32, 128, 128),
            I(832, 384, 192, 384, 48, 128, 128),
        )
        self.avgpool = nn.AvgPool3d(kernel_size=(2, 7, 7), stride=1)
        self.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Conv3d(64, NUM_CLASSES, kernel_size=1, stride=1, bias=True))
        with torch.no_grad():
            self.classifier[1].weight.normal_(0, 0.3)

    forward = vs.S3D.forward


def tiny_swin3d(window, depths, heads):
    return vw.SwinTransformer3d(patch_size=[2, 4, 4], embed_dim=4, depths=depths, num_heads=heads,
                                window_size=window, stochastic_depth_prob=0.0, num_classes=NUM_CLASSES)


def tiny_mvit(builder, div=24, thw=(4, 64, 64)):
    """The builder's own 16-block setting with every width divided by div,
    for a thw clip."""
    cap = {}

    def grab(block_setting, **kw):
        cap.update(kw, block_setting=block_setting)
        raise StopIteration

    orig, vm._mvit = vm._mvit, grab
    try:
        builder()
    except StopIteration:
        pass
    finally:
        vm._mvit = orig
    bs = [vm.MSBlockConfig(num_heads=c.num_heads, input_channels=c.input_channels // div,
                           output_channels=c.output_channels // div, kernel_q=c.kernel_q, kernel_kv=c.kernel_kv,
                           stride_q=c.stride_q, stride_kv=c.stride_kv) for c in cap["block_setting"]]
    return vm.MViT(spatial_size=thw[1:], temporal_size=thw[0], block_setting=bs,
                   residual_pool=cap.get("residual_pool", False),
                   residual_with_cls_embed=cap.get("residual_with_cls_embed", True),
                   rel_pos_embed=cap.get("rel_pos_embed", False), proj_after_attn=cap.get("proj_after_attn", False),
                   num_classes=NUM_CLASSES)


C3, NT, P1 = vr.Conv3DSimple, vr.Conv3DNoTemporal, vr.Conv2Plus1D
MODELS = {
    # name: (arch, builder, input shape)
    "r3d_18": ("r3d_18", lambda: TinyVideoResNet([C3] * 4, [1, 1, 1, 1], False), [1, 3, 8, 32, 32]),
    "mc3_18": ("mc3_18", lambda: TinyVideoResNet([C3] + [NT] * 3, [1, 1, 1, 1], False), [1, 3, 8, 32, 32]),
    "r2plus1d_18": ("r2plus1d_18", lambda: TinyVideoResNet([P1] * 4, [1, 1, 1, 1], True), [1, 3, 8, 32, 32]),
    # two blocks a stage (blocks after the first, no downsample) and an odd clip length
    "r3d_18_deep": ("r3d_18", lambda: TinyVideoResNet([C3] * 4, [2, 2, 1, 1], False), [1, 3, 5, 24, 40]),
    # 24 frames: T after the features = 3, so the (2, 7, 7) pool slides
    "s3d": ("s3d", TinyS3D, [1, 3, 24, 224, 224]),
    # the release's (8, 7, 7) window: tokens 8 x 16 x 18 (padded, shifted in
    # H and W), windows shrinking to the size in later stages
    "swin3d_t": ("swin3d_t", lambda: tiny_swin3d([8, 7, 7], [2, 2, 2, 2], [1, 2, 2, 4]), [1, 3, 16, 64, 72]),
    # a (4, 5, 5) window (its bias table is as long as (5, 4, 5)'s), odd clip
    # sizes padded by the patch embedding, a shift along time too
    "swin3d_odd": ("swin3d_b", lambda: tiny_swin3d([4, 5, 5], [2, 2], [2, 2]), [1, 3, 13, 50, 60]),
    # the releases' 16 blocks and strides at width / 24 on a 4 x 64 x 64 clip
    # (tokens 2 x 16 x 16, kv pooled to 2 x 2 throughout)
    "mvit_v2_s": ("mvit_v2_s", lambda: tiny_mvit(vm.mvit_v2_s), [1, 3, 4, 64, 64]),
    "mvit_v1_b": ("mvit_v1_b", lambda: tiny_mvit(vm.mvit_v1_b), [1, 3, 4, 64, 64]),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    only = set(sys.argv[1:])
    for seed, (name, (arch, build, shape)) in enumerate(MODELS.items()):
        if only and name not in only:
            continue
        torch.manual_seed(seed)
        m = build()
        randomise(m, seed)
        m.eval()
        with torch.no_grad():
            y = m(tiny_input(shape))
        sd = m.state_dict()
        # relative_position_index is a derived buffer (1.2 MB a block for the
        # (8, 7, 7) window): swin3d_t keeps none (Light infers the window from
        # the table), swin3d_odd only the first block's (its table alone is
        # ambiguous).
        keep = "features.0.0.attn.relative_position_index" if name == "swin3d_odd" else None
        sd = {k: v for k, v in sd.items() if not k.endswith("relative_position_index") or k == keep}
        torch.save(sd, os.path.join(OUT, name + ".pth"))
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump({"arch": arch, "input_shape": shape, "logits": [f8(v) for v in y.flatten().tolist()]}, f)
        print(name, tuple(y.shape), y.flatten()[:4].tolist())
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(list(MODELS), f)
    if only and "preprocess" not in only:
        return

    # VideoClassification on uint8 frames (T, C, H, W), as from read_video.
    g = torch.Generator().manual_seed(7)
    cases = []
    for (h, w), crop, resize in [((37, 50), (20, 24), (26, 35)), ((45, 60), (21, 27), (30, 41)),
                                 ((37, 50), (20, 24), (29,)), ((61, 45), (22, 21), (26,))]:
        frames = torch.randint(0, 256, (2, h, w, 3), generator=g, dtype=torch.uint8)
        t = VideoClassification(crop_size=crop, resize_size=resize)
        out = t(frames.permute(0, 3, 1, 2))  # channels-last strides, as read_video's TCHW
        cases.append({"w": w, "h": h, "crop": list(crop), "resize": list(resize),
                      "frames": frames.flatten().tolist(), "out": [f8(v) for v in out.flatten().tolist()]})
    with open(os.path.join(OUT, "preprocess.json"), "w") as f:
        json.dump(cases, f)


if __name__ == "__main__":
    main()

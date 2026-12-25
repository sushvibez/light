#!/usr/bin/env python3
"""Tiny torchvision RAFT references for models/torchvision_raft_test.go.

    python -I scripts/verify/ref_torchvision_raft.py

Builds torchvision.models.optical_flow RAFT with torchvision's own _raft
builder at reduced widths: "large" (ResidualBlock encoders, instance norm
features, batch norm context, radius 4, the 1 x 5 / 5 x 1 GRU pair and a
convex upsampling mask with 16 hidden channels) and "small" (BottleneckBlock
encoders, no context norm, radius 3, one 3 x 3 GRU, bilinear upsampling).
Seeds them, randomises every BatchNorm2d, and writes into
models/testdata/torchvision-raft-tiny/:

  <name>.pth          the state_dict
  <name>.json         {"arch", "iters", "h", "w"}
  <name>_flow1.npy    the upsampled flow after the first update (1, 2, H, W)
  <name>_flowN.npy    after the last update
  colors.json         flow_to_image on a small synthetic flow

The frames (1, 3, 128, 144) in [-1, 1] are x1[i] = sin(0.7 i + 0.3) cos(0.013 i)
and x2 = x1 rolled by (3, 5) pixels plus 0.1 cos(0.31 i). Torchvision
0.29.2, CPU, F32. Nothing is downloaded.
"""
import json, os, importlib

import numpy as np
import torch
from torch import nn
from torchvision.utils import flow_to_image

rf = importlib.import_module("torchvision.models.optical_flow.raft")

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata", "torchvision-raft-tiny")
H, W, ITERS = 128, 144, 3


def frames():
    n = 3 * H * W
    i = np.arange(n, dtype=np.float64)
    x1 = (np.sin(0.7 * i + 0.3) * np.cos(0.013 * i)).astype(np.float32).reshape(1, 3, H, W)
    x2 = np.roll(x1, (3, 5), axis=(2, 3)) + (0.1 * np.cos(0.31 * i)).astype(np.float32).reshape(1, 3, H, W)
    return torch.from_numpy(x1), torch.from_numpy(x2.astype(np.float32))


def large():
    return rf._raft(
        feature_encoder_layers=(8, 8, 12, 16, 24), feature_encoder_block=rf.ResidualBlock,
        feature_encoder_norm_layer=nn.InstanceNorm2d,
        context_encoder_layers=(8, 8, 12, 16, 20), context_encoder_block=rf.ResidualBlock,
        context_encoder_norm_layer=nn.BatchNorm2d,
        corr_block_num_levels=4, corr_block_radius=4,
        motion_encoder_corr_layers=(16, 12), motion_encoder_flow_layers=(8, 6), motion_encoder_out_channels=12,
        recurrent_block_hidden_state_size=8, recurrent_block_kernel_size=((1, 5), (5, 1)),
        recurrent_block_padding=((0, 2), (2, 0)), flow_head_hidden_size=12, use_mask_predictor=False,
        mask_predictor=rf.MaskPredictor(in_channels=8, hidden_size=16, multiplier=0.25))


def small():
    return rf._raft(
        feature_encoder_layers=(8, 8, 12, 16, 24), feature_encoder_block=rf.BottleneckBlock,
        feature_encoder_norm_layer=nn.InstanceNorm2d,
        context_encoder_layers=(8, 8, 12, 16, 20), context_encoder_block=rf.BottleneckBlock,
        context_encoder_norm_layer=None,
        corr_block_num_levels=4, corr_block_radius=3,
        motion_encoder_corr_layers=(16,), motion_encoder_flow_layers=(8, 6), motion_encoder_out_channels=12,
        recurrent_block_hidden_state_size=8, recurrent_block_kernel_size=(3,), recurrent_block_padding=(1,),
        flow_head_hidden_size=12, use_mask_predictor=False)


MODELS = {"large": ("raft_large", large), "small": ("raft_small", small)}


def main():
    os.makedirs(OUT, exist_ok=True)
    x1, x2 = frames()
    for seed, (name, (arch, build)) in enumerate(MODELS.items()):
        torch.manual_seed(seed)
        m = build()
        g = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            for mod in m.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    n = mod.num_features
                    mod.weight.copy_(torch.rand(n, generator=g) + 0.5)
                    mod.bias.copy_(torch.randn(n, generator=g) * 0.1)
                    mod.running_mean.copy_(torch.randn(n, generator=g) * 0.1)
                    mod.running_var.copy_(torch.rand(n, generator=g) + 0.5)
        m.eval()
        with torch.no_grad():
            flows = m(x1, x2, num_flow_updates=ITERS)
        torch.save(m.state_dict(), os.path.join(OUT, name + ".pth"))
        np.save(os.path.join(OUT, name + "_flow1.npy"), flows[0].numpy())
        np.save(os.path.join(OUT, name + "_flowN.npy"), flows[-1].numpy())
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump({"arch": arch, "iters": ITERS, "h": H, "w": W}, f)
        print(name, [float(fl.abs().max()) for fl in flows])

    # flow_to_image on a synthetic (2, 12, 16) flow: every direction and magnitude
    yy, xx = np.meshgrid(np.arange(12, dtype=np.float32) - 5.5, np.arange(16, dtype=np.float32) - 7.5, indexing="ij")
    fl = torch.from_numpy(np.stack([xx * 1.3, yy * 0.7]).astype(np.float32))
    img = flow_to_image(fl)
    with open(os.path.join(OUT, "colors.json"), "w") as f:
        json.dump({"w": 16, "h": 12, "flow": fl.flatten().tolist(), "rgb": img.flatten().tolist()}, f)


if __name__ == "__main__":
    main()

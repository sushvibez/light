#!/usr/bin/env python3
"""torchvision detection-op references (CPU, F32) for ops/detection_test.go.

    python -I scripts/verify/ref_detection_ops.py [out.json]

Writes ops/testdata/detection_ops.json with:
  conv      nn.Conv2d with dilation (and groups, stride, padding)
  roi_align torchvision.ops.roi_align, aligned on / off, fixed and adaptive
            sampling, RoIs partly or wholly outside the map, two images
  msroi     torchvision.ops.MultiScaleRoIAlign over four levels
  nms       torchvision.ops.nms, with exactly tied scores (stable order)
  bnms      torchvision.ops.batched_nms, both the coordinate trick (<= 1000
            boxes) and the per-class path (more)
  decode    BoxCoder.decode_single (weights, the dw / dh clamp)
  anchors   AnchorGenerator on two feature maps
  levels    LevelMapper
  upsample  F.interpolate(mode="bilinear") as the segmentation heads call it
Nothing is downloaded.
"""
import json, math, os, sys

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import ops
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.ops.poolers import LevelMapper

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "ops", "testdata", "detection_ops.json")
torch.manual_seed(0)


def r(t):
    return [float(np.format_float_positional(np.float32(v), unique=True, trim="-")) for v in t.detach().flatten().tolist()]


def rand_boxes(n, size, minwh=2.0, maxwh=None):
    maxwh = maxwh or size / 2
    xy = torch.rand(n, 2) * size
    wh = torch.rand(n, 2) * (maxwh - minwh) + minwh
    return torch.cat([xy, xy + wh], 1)


out = {}

cases = []
for (C, O, k, s, p, d, g) in [(3, 4, 3, 1, 2, 2, 1), (4, 6, 3, 1, 3, 3, 2), (5, 5, 3, 2, 2, 2, 5), (3, 2, 1, 1, 0, 2, 1), (2, 3, 5, 1, 4, 2, 1)]:
    x = torch.randn(2, C, 11, 9)
    conv = torch.nn.Conv2d(C, O, k, stride=s, padding=p, dilation=d, groups=g, bias=True)
    with torch.no_grad():
        y = conv(x)
    cases.append({"c": C, "o": O, "k": k, "stride": s, "pad": p, "dil": d, "groups": g, "x_shape": list(x.shape),
                  "x": r(x), "w": r(conv.weight), "b": r(conv.bias), "y_shape": list(y.shape), "y": r(y)})
out["conv"] = cases

cases = []
x = torch.randn(2, 3, 13, 17)
rois = torch.cat([torch.tensor([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0], [0.0]]),
                  torch.tensor([[1.3, 2.2, 20.5, 30.1], [-5.0, -3.0, 8.0, 6.5], [30.0, 25.0, 60.0, 50.0],
                                [0.0, 0.0, 0.4, 0.3], [10.2, 11.7, 10.9, 12.1], [60.0, 40.0, 70.0, 52.0],
                                [-20.0, -20.0, -4.0, -1.0]])], 1)
for aligned in (False, True):
    for sampling in (2, 0, -1):
        for scale, oh, ow in ((0.25, 7, 7), (0.5, 3, 5)):
            y = ops.roi_align(x, rois, (oh, ow), spatial_scale=scale, sampling_ratio=sampling, aligned=aligned)
            cases.append({"aligned": aligned, "sampling": sampling, "scale": scale, "out": [oh, ow], "y": r(y)})
out["roi_align"] = {"x_shape": list(x.shape), "x": r(x), "rois": r(rois), "cases": cases}

# MultiScaleRoIAlign on an FPN-like pyramid of a 2-image batch (image
# sizes 64 x 96 and 60 x 90, padded to 64 x 96).
feats = {str(i): torch.randn(2, 4, 64 // 2 ** (i + 2), 96 // 2 ** (i + 2)) for i in range(4)}
pool = ops.MultiScaleRoIAlign(["0", "1", "2", "3"], 7, 2)
b0 = torch.cat([rand_boxes(6, 60, 2, 50), torch.tensor([[0.0, 0.0, 90.0, 60.0], [5.0, 5.0, 6.0, 6.0]])])
b1 = rand_boxes(5, 55, 2, 40)
with torch.no_grad():
    y = pool(feats, [b0, b1], [(64, 96), (60, 90)])
out["msroi"] = {"shapes": [list(f.shape) for f in feats.values()], "feats": [r(f) for f in feats.values()],
                "boxes": [r(b0), r(b1)], "image_sizes": [[64, 96], [60, 90]], "y": r(y),
                "scales": pool.scales, "levels": LevelMapper(2, 5)([b0, b1]).tolist()}

cases = []
for n, size, thr in ((60, 100, 0.5), (200, 300, 0.7), (40, 50, 0.3)):
    b = rand_boxes(n, size)
    s = torch.rand(n)
    cases.append({"boxes": r(b), "scores": r(s), "iou": thr, "keep": ops.nms(b, s, thr).tolist()})
# Exact ties: equal scores keep the input order.
b = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [0, 0, 10, 10.5], [51, 51, 60, 60], [80, 80, 90, 90.0]])
s = torch.tensor([0.5, 0.5, 0.5, 0.9, 0.5, 0.5])
cases.append({"boxes": r(b), "scores": r(s), "iou": 0.5, "keep": ops.nms(b, s, 0.5).tolist()})
out["nms"] = cases

cases = []
for n, ncls, thr in ((300, 5, 0.5), (1500, 7, 0.5), (900, 3, 0.6)):
    b = rand_boxes(n, 200, 4, 60)
    s = torch.rand(n)
    c = torch.randint(0, ncls, (n,))
    cases.append({"boxes": r(b), "scores": r(s), "classes": c.tolist(), "iou": thr,
                  "keep": ops.batched_nms(b, s, c, thr).tolist()})
out["bnms"] = cases

cases = []
for w, k in (((10.0, 10.0, 5.0, 5.0), 3), ((1.0, 1.0, 1.0, 1.0), 1)):
    coder = det_utils.BoxCoder(w)
    ref = rand_boxes(20, 100)
    rel = torch.randn(20, 4 * k) * 2
    rel[0, 2] = 30.0  # clamped
    rel[1, 3] = 40.0
    y = coder.decode_single(rel, ref)
    cases.append({"weights": list(w), "ref": r(ref), "rel": r(rel), "y": r(y)})
out["decode"] = cases

sizes = ((32, 32 * 2 ** (1 / 3), 32 * 2 ** (2 / 3)), (64,))
ratios = ((0.5, 1.0, 2.0), (0.5, 1.0, 2.0))
ag = AnchorGenerator(sizes, ratios)
il = ImageList(torch.zeros(1, 3, 96, 128), [(90, 120)])
fm = [torch.zeros(1, 4, 12, 16), torch.zeros(1, 4, 6, 8)]
a = ag(il, fm)[0]
out["anchors"] = {"sizes": [list(map(float, s)) for s in sizes], "ratios": [list(x) for x in ratios],
                  "grids": [[12, 16], [6, 8]], "strides": [[8, 8], [16, 16]],
                  "cell": [r(c) for c in ag.cell_anchors], "anchors": r(a)}

b = torch.cat([rand_boxes(50, 800, 1, 600), torch.tensor([[0, 0, 112.0, 112.0], [0, 0, 224.0, 224.0], [0, 0, 448.0, 448.0]])])
out["levels"] = {"boxes": r(b), "levels": LevelMapper(2, 5)([b]).tolist()}

cases = []
for (h, w, oh, ow, ac) in ((5, 7, 40, 56, False), (9, 6, 17, 13, False), (4, 4, 13, 13, True), (65, 65, 33, 33, False)):
    x = torch.randn(1, 2, h, w)
    y = F.interpolate(x, size=(oh, ow), mode="bilinear", align_corners=ac)
    cases.append({"in": [h, w], "out": [oh, ow], "align": ac, "x": r(x), "y": r(y)})
out["upsample"] = cases

with open(OUT, "w") as f:
    json.dump(out, f, separators=(",", ":"))
print("wrote", OUT, os.path.getsize(OUT), "bytes")

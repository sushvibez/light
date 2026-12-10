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
import copy, json, os, sys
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
    # Seeds are the position in this order; later additions go at the end
    # so the earlier references keep theirs.
    order = sorted((set(SEG) | set(DET)) - set(DET_LATER)) + DET_LATER
    for i, name in enumerate(order):
        if name not in names:
            continue
        ref = run_seg(name, i) if name in SEG else run_det(name, DET_SEED.get(name, i))
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump(ref, f)
        print(name, "ok")
    done = sorted(n[:-5] for n in os.listdir(OUT) if n.endswith(".json") and n != "manifest.json")
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(done, f)
    total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
    print(f"{total / 1e6:.2f} MB in {OUT}")


# --- detection ----------------------------------------------------------------

from torchvision.ops import boxes as box_ops, misc as misc_ops
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool, LastLevelP6P7
from torchvision.models.detection import faster_rcnn, mask_rcnn, retinanet, fcos as tv_fcos
from torchvision.models.detection.backbone_utils import BackboneWithFPN

DET_CLASSES = 3
DET_SIZES = [(70, 90), (60, 84)]
DET_MIN, DET_MAX = 64, 128


def det_image(h, w, k):
    """uint8 levels / 255 from a formula the Go test repeats:
    round(127.5 + 120 sin(0.11 (c+1) x + 0.07 y + k) cos(0.05 y - 0.3 c + 0.013 x)) / 255."""
    c = np.arange(3, dtype=np.float64)[:, None, None]
    y = np.arange(h, dtype=np.float64)[None, :, None]
    x = np.arange(w, dtype=np.float64)[None, None, :]
    v = np.round(127.5 + 120 * np.sin(0.11 * (c + 1) * x + 0.07 * y + k) * np.cos(0.05 * y - 0.3 * c + 0.013 * x))
    return torch.from_numpy((v / 255).astype(np.float32))


def fpn_backbone(returned, extra, out_ch, v2):
    norm = nn.BatchNorm2d if v2 else misc_ops.FrozenBatchNorm2d
    body = TinyResNet(resnet.Bottleneck, [1, 1, 1, 1], 4, norm_layer=norm)
    ret = {f"layer{k}": str(v) for v, k in enumerate(returned)}
    chans = [4 * 4 * 2 ** (k - 1) for k in returned]
    return BackboneWithFPN(body, ret, chans, out_ch, extra_blocks=extra, norm_layer=nn.BatchNorm2d if v2 else None)


def rcnn(v2, mask):
    from torchvision.models.detection.rpn import RPNHead
    ch = 16
    bb = fpn_backbone([1, 2, 3, 4], LastLevelMaxPool(), ch, v2)
    kw = dict(min_size=DET_MIN, max_size=DET_MAX, rpn_head=RPNHead(ch, 3, conv_depth=2 if v2 else 1))
    if v2:
        kw["box_head"] = faster_rcnn.FastRCNNConvFCHead((ch, 7, 7), [ch] * 4, [32], norm_layer=nn.BatchNorm2d)
    else:
        kw["box_head"] = faster_rcnn.TwoMLPHead(ch * 49, 32)
    kw["box_predictor"] = faster_rcnn.FastRCNNPredictor(32, DET_CLASSES)
    if not mask:
        return faster_rcnn.FasterRCNN(bb, None, **kw)
    kw["mask_head"] = mask_rcnn.MaskRCNNHeads(ch, [ch] * 4, 1, norm_layer=nn.BatchNorm2d if v2 else None)
    kw["mask_predictor"] = mask_rcnn.MaskRCNNPredictor(ch, ch, DET_CLASSES)
    return mask_rcnn.MaskRCNN(bb, None, **kw)


def retina(v2):
    ch = 32
    extra = LastLevelP6P7(4 * 4 * 8, ch) if v2 else LastLevelP6P7(ch, ch)
    bb = fpn_backbone([2, 3, 4], extra, ch, v2)
    head = retinanet.RetinaNetHead(ch, 9, DET_CLASSES, norm_layer=partial(nn.GroupNorm, 32) if v2 else None)
    return retinanet.RetinaNet(bb, DET_CLASSES, head=head, min_size=DET_MIN, max_size=DET_MAX)


def fcos_model():
    ch = 32
    bb = fpn_backbone([2, 3, 4], LastLevelP6P7(ch, ch), ch, False)
    return tv_fcos.FCOS(bb, DET_CLASSES, min_size=DET_MIN, max_size=DET_MAX)


def keypoint_rcnn():
    from torchvision.models.detection.rpn import RPNHead
    from torchvision.models.detection import keypoint_rcnn as kr
    from torchvision.models.detection._utils import overwrite_eps
    ch = 16
    bb = fpn_backbone([1, 2, 3, 4], LastLevelMaxPool(), ch, False)
    m = kr.KeypointRCNN(bb, None, min_size=DET_MIN, max_size=DET_MAX, rpn_head=RPNHead(ch, 3),
                        box_head=faster_rcnn.TwoMLPHead(ch * 49, 32), box_predictor=faster_rcnn.FastRCNNPredictor(32, 2),
                        keypoint_head=kr.KeypointRCNNHeads(ch, [ch] * 3), keypoint_predictor=kr.KeypointRCNNPredictor(ch, 17))
    # As keypointrcnn_resnet50_fpn with its COCO_V1 weights.
    overwrite_eps(m, 0.0)
    return m


def frcnn_mobilenet(small):
    from torchvision.models.detection.rpn import RPNHead, AnchorGenerator
    f = mobilenetv3.mobilenet_v3_large(width_mult=0.25, norm_layer=misc_ops.FrozenBatchNorm2d).features
    stages = [0] + [i for i, b in enumerate(f) if getattr(b, "_is_cn", False)] + [len(f) - 1]
    ret = {str(stages[k]): str(v) for v, k in enumerate([len(stages) - 2, len(stages) - 1])}
    ch = 16
    bb = BackboneWithFPN(f, ret, [f[int(k)].out_channels for k in ret], ch, extra_blocks=LastLevelMaxPool())
    kw = dict(rpn_score_thresh=0.05)
    if small:
        kw.update(rpn_pre_nms_top_n_test=150, rpn_post_nms_top_n_test=150)
    anchors = AnchorGenerator(((32, 64, 128, 256, 512),) * 3, ((0.5, 1.0, 2.0),) * 3)
    lo, hi = DET_SIZE.get("fasterrcnn_mobilenet_v3_large_fpn", (DET_MIN, DET_MAX))
    return faster_rcnn.FasterRCNN(bb, None, min_size=lo, max_size=hi, rpn_anchor_generator=anchors, rpn_head=RPNHead(ch, 15),
                                  box_head=faster_rcnn.TwoMLPHead(ch * 49, 32),
                                  box_predictor=faster_rcnn.FastRCNNPredictor(32, DET_CLASSES), **kw)


from torchvision.models.detection.ssd import SSDFeatureExtractorVGG


class TinySSDFeatureExtractorVGG(SSDFeatureExtractorVGG):
    """torchvision's SSDFeatureExtractorVGG (SSD300) with every width
    divided: the same modules, so the same state_dict names."""

    def __init__(self, features, c4, c6, e):
        nn.Module.__init__(self)
        _, _, p3, p4, _ = (i for i, layer in enumerate(features) if isinstance(layer, nn.MaxPool2d))
        features[p3].ceil_mode = True
        self.scale_weight = nn.Parameter(torch.ones(c4) * 20)
        self.features = nn.Sequential(*features[:p4])
        extra = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c6, e[0], 1), nn.ReLU(), nn.Conv2d(e[0], e[1], 3, padding=1, stride=2), nn.ReLU()),
            nn.Sequential(nn.Conv2d(e[1], e[2], 1), nn.ReLU(), nn.Conv2d(e[2], e[3], 3, padding=1, stride=2), nn.ReLU()),
            nn.Sequential(nn.Conv2d(e[3], e[2], 1), nn.ReLU(), nn.Conv2d(e[2], e[3], 3), nn.ReLU()),
            nn.Sequential(nn.Conv2d(e[3], e[2], 1), nn.ReLU(), nn.Conv2d(e[2], e[3], 3), nn.ReLU()),
        ])
        fc = nn.Sequential(nn.MaxPool2d(3, 1, 1), nn.Conv2d(c4, c6, 3, padding=6, dilation=6), nn.ReLU(),
                           nn.Conv2d(c6, c6, 1), nn.ReLU())
        extra.insert(0, nn.Sequential(*features[p4:-1], fc))
        self.extra = extra


def ssd300():
    from torchvision.models import vgg
    from torchvision.models.detection import ssd
    from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
    cfg = [4, 4, "M", 8, 8, "M", 16, 16, 16, "M", 32, 32, 32, "M", 32, 32, 32, "M"]
    bb = TinySSDFeatureExtractorVGG(vgg.make_layers(cfg), 32, 48, [16, 32, 8, 16])
    gen = DefaultBoxGenerator([[2], [2, 3], [2, 3], [2, 3], [2], [2]], scales=[0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05],
                              steps=[8, 16, 32, 64, 100, 300])
    return ssd.SSD(bb, gen, (300, 300), DET_CLASSES, image_mean=[0.48235, 0.45882, 0.40784],
                   image_std=[1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])


def ssdlite320():
    from torchvision.models.detection import ssd, ssdlite
    from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
    norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
    f = mobilenetv3.mobilenet_v3_large(width_mult=0.25, reduced_tail=True, norm_layer=norm).features
    stages = [0] + [i for i, b in enumerate(f) if getattr(b, "_is_cn", False)] + [len(f) - 1]
    bb = ssdlite.SSDLiteFeatureExtractorMobileNet(f, stages[-2], norm, width_mult=0.05, min_depth=16)
    gen = DefaultBoxGenerator([[2, 3] for _ in range(6)], min_ratio=0.2, max_ratio=0.95)
    chans = det_utils_retrieve(bb, (320, 320))
    head = ssdlite.SSDLiteHead(chans, gen.num_anchors_per_location(), DET_CLASSES, norm)
    return ssd.SSD(bb, gen, (320, 320), DET_CLASSES, head=head, score_thresh=0.001, nms_thresh=0.55, detections_per_img=300,
                   topk_candidates=300, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])


def det_utils_retrieve(m, size):
    from torchvision.models.detection._utils import retrieve_out_channels
    return retrieve_out_channels(m, size)


# Transform sizes other than DET_MIN / DET_MAX (the mobilenet backbones
# have stride 32 on both returned maps).
DET_SIZE = {"fasterrcnn_mobilenet_v3_large_fpn": (320, 480), "fasterrcnn_mobilenet_v3_large_320_fpn": (320, 480)}

# Seeds that pass the noise check below (the default is the position in
# main's order).
DET_SEED = {"keypointrcnn_resnet50_fpn": 100, "fasterrcnn_mobilenet_v3_large_fpn": 40,
            "fasterrcnn_mobilenet_v3_large_320_fpn": 40, "ssd300_vgg16": 103, "ssdlite320_mobilenet_v3_large": 31}

DET_LATER = ["keypointrcnn_resnet50_fpn", "fasterrcnn_mobilenet_v3_large_fpn", "fasterrcnn_mobilenet_v3_large_320_fpn",
             "ssd300_vgg16", "ssdlite320_mobilenet_v3_large"]

DET = {
    "keypointrcnn_resnet50_fpn": keypoint_rcnn,
    "fasterrcnn_mobilenet_v3_large_fpn": lambda: frcnn_mobilenet(False),
    "fasterrcnn_mobilenet_v3_large_320_fpn": lambda: frcnn_mobilenet(True),
    "ssd300_vgg16": ssd300,
    "ssdlite320_mobilenet_v3_large": ssdlite320,
    "fasterrcnn_resnet50_fpn": lambda: rcnn(False, False),
    "fasterrcnn_resnet50_fpn_v2": lambda: rcnn(True, False),
    "maskrcnn_resnet50_fpn": lambda: rcnn(False, True),
    "maskrcnn_resnet50_fpn_v2": lambda: rcnn(True, True),
    "retinanet_resnet50_fpn": lambda: retina(False),
    "retinanet_resnet50_fpn_v2": lambda: retina(True),
    "fcos_resnet50_fpn": fcos_model,
}

# The Go side reproduces torchvision's F32 arithmetic but not its summation
# order, so its head outputs differ by about 1e-6 relative. A reference is
# only kept when such differences cannot change the result: the model is
# rerun with every head output (RPN objectness and deltas, box classifier
# and regression, dense head logits) scaled by 1 + NOISE * N(0, 1) a few
# times, and every rerun must give the same detections (labels, boxes,
# scores to 1e-3). This covers top-k cuts, score thresholds and NMS
# decisions on IoU or score near-ties. Mask boxes must also keep their
# integer edges (paste_masks_in_image truncates) PASTE_EPS from an integer.
NOISE, RERUNS, PASTE_EPS = 1e-5, 6, 1e-3
# The F32 boxes must also stay within F64_EPS (relative to max(1, |x|)) of
# the same model run in F64, five times under the Go test's 1e-4.
F64_EPS = 2e-5


def noisy(m, g):
    def jitter(t):
        return t * (1 + NOISE * torch.randn(t.shape, generator=g))

    def hook(mod, args, out):
        if isinstance(out, dict):
            return {k: jitter(v) for k, v in out.items()}
        if isinstance(out, tuple):
            return tuple([jitter(x) for x in v] if isinstance(v, list) else jitter(v) for v in out)
        return jitter(out)
    mods = [m.rpn.head, m.roi_heads.box_predictor] if hasattr(m, "rpn") else [m.head]
    if getattr(m, "roi_heads", None) is not None and m.roi_heads.keypoint_predictor is not None:
        mods.append(m.roi_heads.keypoint_predictor)
    return [x.register_forward_hook(hook) for x in mods]


def same_dets(a, b):
    """Whether b has a's detections (labels, boxes to 1e-2, scores to
    1e-3), and the largest box change, relative to max(1, |coordinate|)."""
    worst = 0.0
    for x, y in zip(a, b):
        if len(x["scores"]) != len(y["scores"]):
            return False, worst
        for i in range(len(x["scores"])):
            d = (y["boxes"] - x["boxes"][i]).abs().max(1).values + 1e3 * (y["labels"] != x["labels"][i])
            j = int(d.argmin())
            if d[j] > 1e-2 or abs(float(y["scores"][j] - x["scores"][i])) > 1e-3:
                return False, worst
            if "keypoints" in x:
                if (y["keypoints"][j] - x["keypoints"][i]).abs().max() > 1e-2:
                    return False, worst
                if (y["keypoints_scores"][j] - x["keypoints_scores"][i]).abs().max() > 1e-3:
                    return False, worst
            rel = ((y["boxes"][j] - x["boxes"][i]).abs() / x["boxes"][i].abs().clamp(min=1)).max()
            worst = max(worst, float(rel))
    return True, worst


DET_SCALES = {  # (class logit weight scale, background / prior bias)
    "fasterrcnn_resnet50_fpn": (4, 1.0), "fasterrcnn_resnet50_fpn_v2": (4, 1.0),
    "maskrcnn_resnet50_fpn": (100, 7.0), "maskrcnn_resnet50_fpn_v2": (8, 3.0),
    "keypointrcnn_resnet50_fpn": (4, 1.0),
    "fasterrcnn_mobilenet_v3_large_fpn": (60, -3.0), "fasterrcnn_mobilenet_v3_large_320_fpn": (60, -7.0),
    "ssd300_vgg16": (3, 4.0), "ssdlite320_mobilenet_v3_large": (30, 14.0),
    "retinanet_resnet50_fpn": (100, -8.0), "retinanet_resnet50_fpn_v2": (10, -6.0), "fcos_resnet50_fpn": (30, -6.0),
}


# R-CNN box predictor and RPN regression weight scales (default 4, 10):
# the MobileNet backbones' larger features need smaller ones, else the
# boxes move by 1e-2 under the noise below.
RCNN_REG = {"fasterrcnn_mobilenet_v3_large_fpn": (0.5, 1), "fasterrcnn_mobilenet_v3_large_320_fpn": (0.5, 1)}


# Dense heads' box regression weight scale (default 10). RetinaNet v2 at 10
# gave boxes that moved 7e-5 relative between F32 and F64.
DET_REG_SCALE = {"retinanet_resnet50_fpn_v2": 3}


def run_det(name, seed):
    torch.manual_seed(seed)
    m = DET[name]()
    randomise(m, seed)
    with torch.no_grad():
        # A spread of scores and a modest number of detections: the class
        # logits' weight scale and the background bias (R-CNN) or prior
        # bias (dense heads; their towers re-initialised at unit gain, as
        # torchvision's std 0.01 leaves them near zero), picked per model
        # with the noise check below.
        cw, cb = DET_SCALES[name]
        if not hasattr(m, "roi_heads") and hasattr(m.head.classification_head, "module_list"):
            # SSD / SSDlite: per level the last conv gives the logits;
            # the background logit raised by cb.
            K = m.head.classification_head.num_columns
            for blk in m.head.classification_head.module_list:
                conv = blk if isinstance(blk, nn.Conv2d) else blk[-1]
                nn.init.normal_(conv.weight, std=cw / (conv.weight[0].numel() ** 0.5))
                b = torch.zeros(conv.out_channels)
                b[0::K] = cb
                conv.bias.copy_(b)
            for blk in m.head.regression_head.module_list:
                conv = blk if isinstance(blk, nn.Conv2d) else blk[-1]
                nn.init.normal_(conv.weight, std=0.5 / (conv.weight[0].numel() ** 0.5))
            if hasattr(m.backbone, "scale_weight"):
                m.backbone.scale_weight.copy_(20 + torch.rand(m.backbone.scale_weight.numel()))
        elif hasattr(m, "roi_heads"):
            K = m.roi_heads.box_predictor.cls_score.out_features
            m.roi_heads.box_predictor.cls_score.weight.mul_(cw)
            m.roi_heads.box_predictor.cls_score.bias.copy_(torch.tensor([cb] + [0.0] * (K - 1)))
            reg, rpn_reg = RCNN_REG.get(name, (4, 10))
            if name in RCNN_REG:
                # Weak FPN features give every anchor and RoI nearly the
                # same logits.
                for mod in m.backbone.fpn.layer_blocks.modules():
                    if isinstance(mod, nn.Conv2d):
                        mod.weight.mul_(20)
            m.roi_heads.box_predictor.bbox_pred.weight.mul_(reg)
            m.rpn.head.cls_logits.weight.mul_(30)
            m.rpn.head.bbox_pred.weight.mul_(rpn_reg)
        else:
            for mod in list(m.head.classification_head.conv.modules()) + list(m.head.regression_head.conv.modules()):
                if isinstance(mod, nn.Conv2d):
                    nn.init.kaiming_normal_(mod.weight)
            m.head.classification_head.cls_logits.weight.mul_(cw)
            m.head.classification_head.cls_logits.bias.fill_(cb)
            m.head.regression_head.bbox_reg.weight.mul_(DET_REG_SCALE.get(name, 10))
            if hasattr(m.head.regression_head, "bbox_ctrness"):
                m.head.regression_head.bbox_ctrness.weight.mul_(5)
    m.eval()
    images = [det_image(h, w, k) for k, (h, w) in enumerate(DET_SIZES)]
    with torch.no_grad():
        il, _ = m.transform(images)
        out = m(images)
        g = torch.Generator().manual_seed(seed)
        box_sens = 0.0
        for _ in range(RERUNS):
            hs = noisy(m, g)
            alt = m(images)
            for h in hs:
                h.remove()
            ok, sens = same_dets(out, alt)
            if not ok:
                raise SystemExit(f"{name}: detections change under {NOISE} relative noise; pick other biases / seed")
            box_sens = max(box_sens, sens)
        # F32 rounding alone: the same model in F64. A box whose coordinates
        # come out of a cancellation (or a clip) can move by more than the
        # Go test's 1e-4 between any two F32 summation orders.
        out64 = copy.deepcopy(m).double()([x.double() for x in images])
        ok, f64_box = same_dets(out, [{k: v.float() if v.is_floating_point() else v for k, v in o.items()} for o in out64])
        if not ok or f64_box > F64_EPS:
            raise SystemExit(f"{name}: F32 and F64 detections differ (boxes by {f64_box:.2g}); pick other biases / seed")
    margins = []
    lo, hi = DET_SIZE.get(name, (DET_MIN, DET_MAX))
    refs, meta = {}, {"arch": name, "kind": "detection", "sizes": DET_SIZES, "min_size": lo, "max_size": hi,
                      "resized": [list(s) for s in il.image_sizes], "padded": list(il.tensors.shape[-2:]), "counts": []}
    for i, o in enumerate(out):
        n = len(o["scores"])
        meta["counts"].append(n)
        refs[f"boxes{i}"] = o["boxes"].contiguous()
        refs[f"scores{i}"] = o["scores"].contiguous()
        refs[f"labels{i}"] = o["labels"].float().contiguous()
        if "keypoints" in o:
            refs[f"keypoints{i}"] = o["keypoints"].contiguous()
            refs[f"keypoints_scores{i}"] = o["keypoints_scores"].contiguous()
        if "masks" in o:
            refs[f"masks{i}"] = o["masks"][:, 0].contiguous()
            # paste_masks_in_image's integer box edges
            b = o["boxes"]
            M = 28
            sc = float(M + 2) / M
            wh, hh = (b[:, 2] - b[:, 0]) * 0.5 * sc, (b[:, 3] - b[:, 1]) * 0.5 * sc
            xc, yc = (b[:, 2] + b[:, 0]) * 0.5, (b[:, 3] + b[:, 1]) * 0.5
            e = torch.stack([xc - wh, yc - hh, xc + wh, yc + hh], 1)
            if e.numel():
                margins.append(("paste edge", (e - e.round()).abs().min().item(), PASTE_EPS))
    bad = [(w, v, eps) for w, v, eps in margins if v < eps]
    worst = {}
    for w, v, eps in margins:
        worst[w] = min(worst.get(w, 1e9), v)
    meta["margins"] = worst
    print(name, "detections", meta["counts"], "margins", {k: f"{v:.2g}" for k, v in worst.items()}, f"box change under noise {box_sens:.2g}, F32 vs F64 {f64_box:.2g}")
    if bad:
        raise SystemExit(f"{name}: margins too small: {bad[:5]}")
    if name == "keypointrcnn_resnet50_fpn":
        meta["bn_eps"] = 0.0
    sd = {k: v.contiguous() for k, v in m.state_dict().items() if not k.endswith("num_batches_tracked")}
    save_file(sd, os.path.join(OUT, name + ".safetensors"))
    save_file(refs, os.path.join(OUT, name + ".ref.safetensors"))
    return meta


if __name__ == "__main__":
    main()

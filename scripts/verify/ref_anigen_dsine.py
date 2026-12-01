#!/usr/bin/env python3
"""Tiny DSINE reference (hugoycj/DSINE-hub, the torch.hub repo AniGen's
load_dsine uses; CPU, F32) for models/dsine_test.go.

    python -I scripts/verify/ref_anigen_dsine.py <DSINE-hub checkout> <models/testdata> [<AniGen checkout>]

DSINE (Bae & Davison, CVPR 2024): a tf_efficientnet_b5_ap encoder (geffnet,
TF "same" padding, BN eps 1e-3), a U-Net decoder (weight-standardised convs
+ GroupNorm), per-pixel ray encodings, then 5 ConvGRU refinement steps that
rotate each pixel's 5x5 neighbours' normals and convex-upsample x8. The
released network is B5 with a 2048-channel bottleneck; this builds the same
classes (geffnet's GenEfficientNet with the tf_efficientnet arch, bn_eps
1e-3, pad_type same) at channel multiplier 0.25 with 2, 1, 1, 1, 2, 1, 1
repeats (every block kind: residual depthwise-separable and inverted-residual
blocks, k3 / k5, stride 1 / 2, dynamic same padding), a 32-wide conv_head
and decoder (NF 32), feature / hidden dims 16 and 24-wide prediction heads
(INPUT_CHANNELS_DICT[5] set to the tiny encoder's widths). Every parameter
and BN running statistic is random. Writes anigen-dsine/dsine.pt
({"model": state_dict}, as the release) and anigen-dsine.safetensors: the
70x90 input image (in [0, 1]), the Predictor.infer_tensor output (padded to
96x96, FOV-60 intrinsics, cropped back) and AniGen's estimate_normal of it
(x flipped, mapped to [0, 1]).

With an AniGen checkout it also runs AniGen's preprocess_image (rembg
stubbed: the input has alpha) with this tiny DSINE on
trellis-tiny/object.png (96x72 RGBA) and writes the 518x518 RGB and normal
images to anigen-preprocess-rgb.png / anigen-preprocess-normal.png.
"""
import os, sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

src, td = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
import geffnet  # noqa: E402
from geffnet import gen_efficientnet as ge  # noqa: E402
import models.submodules as sm  # noqa: E402
import models.dsine as dm  # noqa: E402
import hubconf  # noqa: E402

CM, DM, TINY_NF, HID, HEAD_H = 0.25, 1.0, 32, 16, 24
ARCH = [  # geffnet's _gen_efficientnet arch_def with fewer repeats (B5 at depth 2.2: 3, 5, 5, 7, 7, 9, 3)
    ['ds_r2_k3_s1_e1_c16_se0.25'], ['ir_r1_k3_s2_e6_c24_se0.25'], ['ir_r1_k5_s2_e6_c40_se0.25'],
    ['ir_r1_k3_s2_e6_c80_se0.25'], ['ir_r2_k5_s1_e6_c112_se0.25'], ['ir_r1_k5_s2_e6_c192_se0.25'],
    ['ir_r1_k3_s1_e6_c320_se0.25'],
]


def tiny_effnet(name, pretrained=False):
    """_gen_efficientnet's model for tf_efficientnet_b5_ap (bn_eps 1e-3, pad_type same) at a
    tiny channel / depth multiplier and a TINY_NF-wide conv_head."""
    assert name == "tf_efficientnet_b5_ap"
    kwargs = dict(bn_eps=ge.BN_EPS_TF_DEFAULT, pad_type="same")
    with ge.layer_config_kwargs(kwargs):
        mk = dict(block_args=ge.decode_arch_def(ARCH, DM), num_features=TINY_NF, stem_size=32,
                  channel_multiplier=CM, act_layer=ge.resolve_act_layer(kwargs, "swish"),
                  norm_kwargs=ge.resolve_bn_args(kwargs), **kwargs)
        return ge.GenEfficientNet(**mk)


sm.geffnet.create_model = tiny_effnet
enc = tiny_effnet("tf_efficientnet_b5_ap")
outs = [b[-1].conv_pwl.out_channels if hasattr(b[-1], "conv_pwl") else b[-1].conv_pw.out_channels for b in enc.blocks]
dm.INPUT_CHANNELS_DICT[5] = [TINY_NF, outs[4], outs[2], outs[1], outs[0]]
print("tiny encoder: stem", enc.conv_stem.out_channels, "stages", outs, "head", TINY_NF,
      "blocks", [len(b) for b in enc.blocks])
_head = dm.get_prediction_head
dm.get_prediction_head = lambda i, h, o: _head(i, HEAD_H, o)  # 128 / 64 hidden in the release


def tiny_dsine():
    """DSINE.__init__ with the decoder at NF = TINY_NF (the bottleneck must equal the encoder's
    conv_head width) and feature / hidden dims HID (64 in the release); forward is DSINE's."""
    m = dm.DSINE.__new__(dm.DSINE)
    torch.nn.Module.__init__(m)
    m.downsample_ratio, m.ps, m.num_iter = 8, 5, 5
    m.encoder = sm.Encoder(B=5, pretrained=False)
    m.output_dim, m.feature_dim, m.hidden_dim = 3, HID, HID
    m.decoder = dm.Decoder([3, HID, HID], B=5, NF=TINY_NF, BN=False)
    m.ray_relu = sm.RayReLU(eps=1e-2)
    h = w = 2000
    pc = torch.ones(3, h, w)
    pc[0] = torch.arange(w).float()[None, :] + 0.5
    pc[1] = torch.arange(h).float()[:, None] + 0.5
    m.pixel_coords = pc[None]
    m.gru = sm.ConvGRU(hidden_dim=HID, input_dim=HID + 2, ks=m.ps)
    m.pad = (m.ps - 1) // 2
    m.prob_head = dm.get_prediction_head(HID + 2, 64, m.ps * m.ps)
    m.xy_head = dm.get_prediction_head(HID + 2, 64, m.ps * m.ps * 2)
    m.angle_head = dm.get_prediction_head(HID + 2, 64, m.ps * m.ps)
    m.up_prob_head = dm.get_prediction_head(HID + 2, 64, 9 * m.downsample_ratio * m.downsample_ratio)
    return m


torch.manual_seed(3)
model = tiny_dsine().eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        if n.endswith("bias"):
            p.copy_(0.1 * torch.randn_like(p))
        elif p.dim() == 1:  # BN / GN gamma
            p.copy_(1 + 0.2 * torch.randn_like(p))
        else:
            fan = p[0].numel()
            p.copy_(torch.randn_like(p) * (1.5 / fan) ** 0.5)
    for n, b in model.named_buffers():
        if n.endswith("running_mean"):
            b.copy_(0.1 * torch.randn_like(b))
        elif n.endswith("running_var"):
            b.copy_(0.5 + torch.rand_like(b))

out = os.path.join(td, "anigen-dsine")
os.makedirs(out, exist_ok=True)
torch.save({"model": model.state_dict()}, os.path.join(out, "dsine.pt"))

pred = hubconf.Predictor.__new__(hubconf.Predictor)  # its __init__ pins CUDA
pred.device, pred.model = torch.device("cpu"), model
pred.transform = hubconf.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
torch.manual_seed(4)
H, W = 70, 90
yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
img = torch.stack([xx, yy, 0.5 + 0.5 * torch.sin(6 * xx * yy)], 0)[None]
img = (img + 0.05 * torch.randn_like(img)).clamp(0, 1)
with torch.no_grad():
    n = pred.infer_tensor(img.clone())
an = n.clone()
an[:, 0] = -an[:, 0]
an = (an + 1) / 2
print("normal", tuple(n.shape), "|n| mean", n.norm(dim=1).mean().item(), "z>0", (n[:, 2] > 0).float().mean().item())
save_file({"image": img.contiguous(), "normal": n.contiguous(), "anigen_normal": an.contiguous()},
          os.path.join(td, "anigen-dsine.safetensors"))

if len(sys.argv) > 3:
    import types
    from PIL import Image
    sys.modules["rembg"] = types.ModuleType("rembg")
    for name, sub in [("anigen", ""), ("anigen.utils", "utils")]:
        mod = types.ModuleType(name)
        mod.__path__ = [os.path.join(sys.argv[3], "anigen", sub)]
        sys.modules[name] = mod
    from anigen.utils.image_utils import preprocess_image
    obj = Image.open(os.path.join(td, "trellis-tiny", "object.png"))
    with torch.no_grad():
        rgb, nrm = preprocess_image(obj, pred, "cpu")
    rgb.save(os.path.join(td, "anigen-preprocess-rgb.png"))
    nrm.save(os.path.join(td, "anigen-preprocess-normal.png"))
    print("preprocess", rgb.size, nrm.size)

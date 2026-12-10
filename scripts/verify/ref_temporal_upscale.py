"""Reference for Light's temporal upscaler (models/temporal_upscale.go).

Runs TecoGAN-PyTorch's own FRNet (skycrapers/TecoGAN-PyTorch, Apache 2.0:
codes/models/networks/tecogan_nets.py and codes/utils/net_utils.py) with
tiny deterministic weights and writes models/testdata/temporal-sr-tiny/
ref.safetensors.

FNet's widths are fixed in that code (32 to 256 channels, about 1.75M
weights), so the weights are not stored: every tensor is filled from an
integer hash that models/temporal_upscale_test.go repeats, listed in
weights.json (name, shape, seed, gain); only inputs and outputs are saved.

Usage: python -I scripts/verify/ref_temporal_upscale.py <TecoGAN-PyTorch dir>
"""

import json
import math
import os
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file

src = sys.argv[1]
sys.path.insert(0, os.path.join(src, "codes"))
# tecogan_nets imports a profiler and scipy / cv2 helpers it does not need here.
ms = types.ModuleType("metrics.model_summary")
ms.register = ms.parse_model_info = lambda *a, **k: None
sys.modules["metrics"] = types.ModuleType("metrics")
sys.modules["metrics.model_summary"] = ms
du = types.ModuleType("utils.data_utils")
du.float32_to_uint8 = lambda x: np.uint8(np.clip(np.round(x * 255), 0, 255))
sys.modules["utils.data_utils"] = du

from models.networks.tecogan_nets import FRNet  # noqa: E402
from utils.net_utils import backward_warp  # noqa: E402

torch.set_grad_enabled(False)
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata", "temporal-sr-tiny")
os.makedirs(OUT, exist_ok=True)


def unit(n, seed):
    """n values in [-0.5, 0.5) from an integer hash (exact in float32)."""
    i = np.arange(n, dtype=np.uint64)
    h = (i * np.uint64(2654435761) + np.uint64(seed) * np.uint64(40503) + np.uint64(12345)) % np.uint64(1 << 32)
    h = (h ^ (h >> np.uint64(15))) * np.uint64(2246822519) % np.uint64(1 << 32)
    return (h.astype(np.float64) / float(1 << 32) - 0.5).astype(np.float32)


def fill(net, manifest):
    """Every parameter, in state_dict order: hash values times a gain,
    listed in manifest (name, shape, seed, gain) for the Go test."""
    sd = dict(net.named_parameters())
    for k, (name, t) in enumerate(sd.items()):
        n = t.numel()
        if name.endswith(".bias"):
            gain = 0.1
        else:
            # ConvTranspose2d weights are (in, out, kh, kw); fan-in from the
            # input side either way.
            fan = t.shape[1] * t.shape[2] * t.shape[3] if "conv_up" not in name else t.shape[0] * t.shape[2] * t.shape[3] / 4
            gain = 2.0 / math.sqrt(fan)
            if name.startswith("fnet.flow.2"):
                gain *= 10
        gain = float(np.float32(gain))
        t.copy_(torch.from_numpy(unit(n, k) * np.float32(gain)).reshape(t.shape))
        manifest.append({"name": name, "shape": list(t.shape), "seed": k, "gain": gain})
    print("filled", len(sd), "tensors,", sum(t.numel() for t in sd.values()), "values")


def frames(t, h, w):
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    out = []
    for f in range(t):
        planes = []
        for c in range(3):
            v = 0.5 + 0.4 * np.sin(0.45 * (x - 1.5 * f) + 0.3 * y + 1.7 * c) * np.cos(0.2 * y - 0.6 * f + c)
            planes.append(v)
        out.append(np.stack(planes))
    return torch.from_numpy(np.stack(out).astype(np.float32))


ref = {}
manifests = {}
T, H, W = 3, 12, 20
lr = frames(T, H, W)
ref["lr"] = lr.contiguous()
for name, deg, scale in [("bd4", "BD", 4), ("bi2", "BI", 2)]:
    net = FRNet(in_nc=3, out_nc=3, nf=8, nb=2, degradation=deg, scale=scale).eval()
    manifest = []
    fill(net, manifest)
    manifests[name] = manifest
    s = scale
    prev_lr = torch.zeros(1, 3, H, W)
    prev_hr = torch.zeros(1, 3, s * H, s * W)
    hrs = []
    for i in range(T):
        cur = lr[i:i + 1]
        if i == 1:
            ref[f"{name}_flow"] = net.fnet(cur, prev_lr).contiguous()
        hr = net.step(cur, prev_lr, prev_hr)
        hrs.append(hr)
        prev_lr, prev_hr = cur, hr
    ref[f"{name}_hr"] = torch.cat(hrs).contiguous()
    ref[f"{name}_u8"] = torch.from_numpy(net.infer_sequence(lr, "cpu").copy())  # t, h, w, c
    print(name, "flow max", ref[f"{name}_flow"].abs().max().item(), "hr range", ref[f"{name}_hr"].min().item(), ref[f"{name}_hr"].max().item())

# The warp alone: motion of several pixels, off every edge.
g = torch.Generator().manual_seed(7)
x = torch.rand(2, 3, 9, 13, generator=g)
flow = (torch.rand(2, 2, 9, 13, generator=g) - 0.5) * 12
ref["warp_x"], ref["warp_flow"], ref["warp_out"] = x, flow, backward_warp(x, flow).contiguous()

save_file(ref, os.path.join(OUT, "ref.safetensors"))
with open(os.path.join(OUT, "weights.json"), "w") as f:
    json.dump(manifests, f, indent=1)
print("wrote", os.path.join(OUT, "ref.safetensors"))

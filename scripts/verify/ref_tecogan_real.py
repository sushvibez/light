"""Real-weight reference for Light's temporal upscaler (TecoGAN / FRVSR).

Runs TecoGAN-PyTorch's own FRNet (skycrapers/TecoGAN-PyTorch) with a
released checkpoint (TecoGAN_BD_iter500000.pth etc., Google Drive links in
its README) on one Vid4 sequence, the way its test does (reflect padding of
5 frames in front, codes/models/base_model.py pad_sequence), on the CPU in
F32, and saves one step teacher-forced: the frame, the last frame, the last
output, FNet's motion and the new output. The whole-sequence reference is
the test script's own result PNGs (bash test.sh BD TecoGAN/...).

  stage <TecoGAN-PyTorch> <weights.pth> <BD|BI> <lr sequence dir> <out.safetensors> [frame]
  psnr  <TecoGAN-PyTorch> <gt dir> <pred dir> [<pred dir 2>]

psnr uses the release's own MetricCalculator (PSNR on Y, as its test.yml
sets) on every sequence of <gt dir>: each prediction against the ground
truth, and with a second prediction folder, the two against each other
(RGB and Y).
"""

import os
import sys
import types

import cv2
import numpy as np
import torch
from safetensors.torch import save_file


def load_codes(src):
    sys.path.insert(0, os.path.join(src, "codes"))
    # tecogan_nets imports a profiler helper it does not need here.
    ms = types.ModuleType("metrics.model_summary")
    ms.register = ms.parse_model_info = lambda *a, **k: None
    if "metrics" not in sys.modules:
        sys.modules["metrics"] = types.ModuleType("metrics")
    sys.modules["metrics.model_summary"] = ms


def read_seq(d):
    names = sorted(n for n in os.listdir(d) if n.endswith(".png"))
    # As PairedFolderDataset reads them: BGR to RGB, / 255.
    return names, np.stack([cv2.imread(os.path.join(d, n))[..., ::-1].astype(np.float32) / 255.0 for n in names])


def stage(src, weights, deg, lr_dir, out, frame):
    load_codes(src)
    from models.networks.tecogan_nets import FRNet
    torch.set_grad_enabled(False)
    net = FRNet(in_nc=3, out_nc=3, nf=64, nb=10, degradation=deg, scale=4).eval()
    net.load_state_dict(torch.load(weights, map_location="cpu"))
    _, lr = read_seq(lr_dir)
    lr = torch.from_numpy(lr).permute(0, 3, 1, 2).contiguous()
    n_pad = 5
    lr = torch.cat([lr[1:1 + n_pad].flip(0), lr], 0)
    t, c, h, w = lr.shape
    prev_lr, prev_hr = torch.zeros(1, c, h, w), torch.zeros(1, c, 4 * h, 4 * w)
    k = n_pad + frame
    ref = {}
    for i in range(k + 1):
        cur = lr[i:i + 1]
        if i == k:
            ref.update(cur=cur, prev=prev_lr, hr_prev=prev_hr, flow=net.fnet(cur, prev_lr))
        hr = net.step(cur, prev_lr, prev_hr)
        prev_lr, prev_hr = cur, hr
    ref["hr"] = hr
    save_file({n: v.contiguous() for n, v in ref.items()}, out)
    print("frame", frame, "of", lr_dir, "size", h, w, "flow max", ref["flow"].abs().max().item(),
          "hr range", hr.min().item(), hr.max().item())


def psnr(src, gt_dir, preds):
    load_codes(src)
    sys.modules.pop("metrics", None)
    sys.modules.pop("metrics.model_summary", None)
    from metrics.metric_calculator import MetricCalculator

    def calc(space):
        return MetricCalculator({"metric": {"PSNR": {"colorspace": space}}, "device": "cpu", "dist": False, "rank": 0})

    def load_u8(d):
        names, x = read_seq(d)
        return names, np.round(x * 255).astype(np.uint8)

    seqs = sorted(os.listdir(gt_dir))
    pairs = [(f"{p} vs GT (Y)", gt_dir, p, "y") for p in preds]
    if len(preds) == 2:
        pairs += [(f"{preds[0]} vs {preds[1]} ({s})", preds[1], preds[0], s) for s in ("rgb", "y")]
    for label, a, b, space in pairs:
        mc = calc(space)
        allv = []
        for s in seqs:
            na, ta = load_u8(os.path.join(a, s))
            nb, tb = load_u8(os.path.join(b, s))
            assert na == nb, (s, len(na), len(nb))
            mc.compute_sequence_metrics(s, ta, tb)
            v = np.array(mc.metric_dict[s]["PSNR"])
            allv.append(v)
            print(f"  {label} {s}: mean {np.mean(v[np.isfinite(v)]) if np.isfinite(v).any() else np.inf:.3f} dB, "
                  f"min {v.min():.3f}, {np.isinf(v).sum()} of {len(v)} frames identical")
        v = np.concatenate(allv)
        fin = v[np.isfinite(v)]
        print(f"{label}: frames {len(v)}, mean {fin.mean() if len(fin) else np.inf:.3f} dB over the "
              f"{len(fin)} non-identical, min {v.min():.3f}; per-sequence mean "
              f"{np.mean([np.mean(x[np.isfinite(x)]) if np.isfinite(x).any() else np.inf for x in allv]):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        stage(*sys.argv[2:7], int(sys.argv[7]) if len(sys.argv) > 7 else 10)
    elif sys.argv[1] == "psnr":
        psnr(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sys.exit(__doc__)

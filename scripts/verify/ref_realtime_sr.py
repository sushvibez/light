"""Tiny-weight references for the real-time upscalers (ROADMAP 1.4 #2).

Usage: python -I ref_realtime_sr.py <light models/testdata> <refs>

<refs> holds the reference code as in each repository (only these files
are needed):
  FSRCNN-pytorch/models.py, FSRCNN-pytorch/utils.py   (yjn870/FSRCNN-pytorch)
  ESPCN-pytorch/models.py                             (yjn870/ESPCN-pytorch)
  Real-ESRGAN/realesrgan/archs/srvgg_arch.py          (xinntao/Real-ESRGAN)

Builds each network from its own class with random weights (F32, CPU),
saves the state dict with torch.save (the .pth format the released weights
use) and the inputs and outputs as safetensors, under
<testdata>/sr-tiny/:

  fsrcnn_x2.pth, fsrcnn_x3.pth  FSRCNN(d=8, s=4, m=2) (released: 56, 12, 4)
  espcn_x2.pth, espcn_x4.pth    ESPCN at its real size (64 / 32 channels)
  srvgg_x4.pth, srvgg_x2.pth    SRVGGNetCompact(num_feat=8, num_conv=3),
                                PReLU and ReLU, saved as {"params": ...} /
                                {"params_ema": ...} like Real-ESRGAN
  ref.safetensors               inputs and outputs, plus FSRCNN x2's whole
                                image path from yjn870's test.py (RGB ->
                                YCbCr, Y through the net, Cb / Cr from
                                Pillow's bicubic, back to RGB as uint8)
"""
import os
import sys
import types

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file


def load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def randomize(model, gen, scale=0.3):
    # Random weights, PReLU slopes of both signs, non-zero biases.
    with torch.no_grad():
        for _, p in model.named_parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * scale)


def main():
    out_root, refs = sys.argv[1], sys.argv[2]
    out = os.path.join(out_root, "sr-tiny")
    os.makedirs(out, exist_ok=True)
    gen = torch.Generator().manual_seed(1234)
    torch.manual_seed(1234)

    fsrcnn = load(os.path.join(refs, "FSRCNN-pytorch", "models.py"), "fsrcnn_models")
    futils = load(os.path.join(refs, "FSRCNN-pytorch", "utils.py"), "fsrcnn_utils")
    espcn = load(os.path.join(refs, "ESPCN-pytorch", "models.py"), "espcn_models")
    # srvgg_arch registers the class with basicsr; a stub registry is enough.
    reg = types.ModuleType("basicsr.utils.registry")

    class _Reg:
        def register(self):
            return lambda c: c
    reg.ARCH_REGISTRY = _Reg()
    for name in ("basicsr", "basicsr.utils"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["basicsr.utils.registry"] = reg
    srvgg = load(os.path.join(refs, "Real-ESRGAN", "realesrgan", "archs", "srvgg_arch.py"), "srvgg_arch")

    ref = {}
    y_in = torch.rand(1, 1, 7, 9, generator=gen)
    rgb_in = torch.rand(1, 3, 6, 5, generator=gen)
    ref["y_in"] = y_in
    ref["rgb_in"] = rgb_in

    for s in (2, 3):
        m = fsrcnn.FSRCNN(scale_factor=s, d=8, s=4, m=2).eval()
        randomize(m, gen)
        torch.save(m.state_dict(), os.path.join(out, f"fsrcnn_x{s}.pth"))
        with torch.no_grad():
            ref[f"fsrcnn_x{s}"] = m(y_in)
        if s == 2:
            fs2 = m
    for s in (2, 4):
        m = espcn.ESPCN(scale_factor=s).eval()
        randomize(m, gen, 0.1)
        torch.save(m.state_dict(), os.path.join(out, f"espcn_x{s}.pth"))
        with torch.no_grad():
            ref[f"espcn_x{s}"] = m(y_in)
    for s, act, key in ((4, "prelu", "params"), (2, "relu", "params_ema")):
        m = srvgg.SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=8, num_conv=3, upscale=s, act_type=act).eval()
        randomize(m, gen, 0.2)
        torch.save({key: m.state_dict()}, os.path.join(out, f"srvgg_x{s}.pth"))
        with torch.no_grad():
            ref[f"srvgg_x{s}"] = m(rgb_in)

    # FSRCNN x2's image path, as in yjn870's test.py (the input is the low
    # resolution image itself; test.py first makes it from an HR image).
    rng = np.random.default_rng(7)
    lr = Image.fromarray(rng.integers(0, 256, size=(7, 9, 3), dtype=np.uint8), "RGB")
    bicubic = lr.resize((lr.width * 2, lr.height * 2), resample=Image.BICUBIC)
    lr_y, _ = futils.preprocess(lr, "cpu")
    _, ycbcr = futils.preprocess(bicubic, "cpu")
    with torch.no_grad():
        preds = fs2(lr_y).clamp(0.0, 1.0)
    preds = preds.mul(255.0).cpu().numpy().squeeze(0).squeeze(0)
    output = np.array([preds, ycbcr[..., 1], ycbcr[..., 2]]).transpose([1, 2, 0])
    output = np.clip(futils.convert_ycbcr_to_rgb(output), 0.0, 255.0).astype(np.uint8)
    ref["image_lr"] = torch.from_numpy(np.array(lr))
    ref["image_fsrcnn_x2"] = torch.from_numpy(output)

    save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
    for k, v in sorted(ref.items()):
        print(k, tuple(v.shape), v.dtype)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Casts a Z-Image transformer folder (the Hub's Tongyi-MAI/Z-Image-Turbo
stores it in F32: ~24.6 GB) to a weight-only FP8 folder: 2-D weights
float8_e4m3fn with a per-tensor F32 `<name>.weight_scale` (W ~= codes *
scale, amax mapped to 448), biases / norms / pad tokens as stored,
config.json copied (~6.2 GB). Loadable in place of the repo's transformer
with diffusion.ZImageLoadOptions{KeepFP8: true, Components: {"transformer":
out}} or `light image -transformer <out>`.

    python scripts/verify/make_zimage_fp8_real.py Tongyi-MAI/Z-Image-Turbo \\
        ~/.cache/light/models/checkpoints/zimage-turbo-fp8 [--no-scale]

The source may be a Hub repo (its transformer/ is downloaded) or a local
transformer folder; --no-scale writes a plain cast. Both relative errors are
printed (make_flux3_fp8_real.convert).
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_flux3_fp8_real import convert  # noqa: E402

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    convert(args[0], os.path.expanduser(args[1]), scaled="--no-scale" not in sys.argv)

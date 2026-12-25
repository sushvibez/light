"""Tiny fixture for FLiTo's optional decontaminate_rgb (the release demo's
fastapi_flito_demo.decontaminate_rgb: pymatting's estimate_foreground_ml).

usage: python ref_flito_decontam.py <pymatting checkout> <out.safetensors>

<pymatting checkout> holds pymatting/foreground/estimate_foreground_ml.py
(pymatting@6d5c4a6). Its kernel is a numba function; numba is replaced by a
stand-in that runs it as plain Python (njit the identity, prange range), so
its scalars are NumPy float32 throughout where numba promotes the terms
with float64 literals to float64: the Go test allows for that difference.

A 40 x 24 image (one level above pymatting's 32-pixel small size) of a
coloured disc over a gradient background, composited with a soft alpha.
Records image (h, w, 3), alpha (h, w), the foreground F and
decontaminate_rgb's uint8 result (as float).
"""

import os
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file

src, out = sys.argv[1], sys.argv[2]
nb = types.ModuleType("numba")
nb.njit = lambda *a, **k: (lambda f: f)
nb.prange = range
sys.modules["numba"] = nb
sys.path.insert(0, src)
from pymatting.foreground.estimate_foreground_ml import estimate_foreground_ml  # noqa: E402

h, w = 24, 40
rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
r = np.hypot(xx - 18.5, yy - 11.0)
alpha = np.clip((8.0 - r) / 3.0, 0, 1)  # a disc with a 3-pixel soft edge
fg = np.stack([0.9 - 0.01 * xx, 0.3 + 0.02 * yy, 0.5 + 0.1 * np.sin(xx / 3)], -1)
bg = np.stack([0.1 + 0.02 * yy, 0.8 - 0.01 * xx, 0.2 + 0.0 * xx], -1)
img = alpha[..., None] * fg + (1 - alpha[..., None]) * bg + rng.normal(0, 0.01, (h, w, 3))
rgb8 = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)

# decontaminate_rgb
F = estimate_foreground_ml(image=rgb8.astype(np.float64) / 255.0, alpha=alpha.astype(np.float64))
dec = np.round(np.clip(F, 0.0, 1.0) * 255.0).astype(np.uint8)

save_file({"image": torch.from_numpy(rgb8.astype(np.float32) / 255), "alpha": torch.from_numpy(alpha.astype(np.float32)),
           "fg": torch.from_numpy(F.astype(np.float32)), "rgb8": torch.from_numpy(dec.astype(np.float32))}, out)
print("F mean", float(F.mean()), "changed pixels", int((dec != rgb8).any(-1).sum()))

"""Rows of ACE Music's initial loop state, torch.randn(24576, width) with seed 42
divided by sqrt(width), as the release's PyTorch backend builds it.

Usage: python -I ref_torch_randn.py models/testdata/ace-music-loop
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for width, rows in ((2048, (0, 1, 12000, 24575)), (32, (0, 1, 2, 24575))):
    g = torch.Generator(device="cpu").manual_seed(42)
    table = torch.randn(24576, width, generator=g) / math.sqrt(width)
    np.save(out / f"initial_{width}.npy", table[list(rows)].numpy())
    np.save(out / f"initial_{width}_rows.npy", np.array(rows, dtype=np.int64))
print(torch.__version__, torch.backends.cpu.get_cpu_capability())

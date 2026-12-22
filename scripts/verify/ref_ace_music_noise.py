"""ACE Music's seeded DiT noise, from the release's own seeded_noise.

Usage: python -I ref_ace_music_noise.py <code-dir> models/testdata/ace-music-noise
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from acemusic.backend.pytorch.dit_noise import seeded_noise  # noqa: E402

out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for rows, seed in ((37, 42), (21, 2**40 + 12345), (16, 0xFFFFFFFFFFFFFFFF)):
    np.save(out / f"noise_{rows}_{seed}.npy", seeded_noise(rows, seed).numpy())
print(sorted(p.name for p in out.iterdir()))

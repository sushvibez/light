#!/usr/bin/env python3
"""Reference dequantizations of the GGUF block types from gguf-py (the
NumPy port of ggml's dequantize_row_* that ships with llama.cpp).

    python -I scripts/verify/make_gguf_dequant_fixtures.py

writes quant/testdata/ggufref/<TYPE>.bin (raw blocks: random quant bytes,
scale fields random or odd: zero, negative zero, subnormal, the largest
F16, negative) and <TYPE>.f32 (gguf.quants.dequantize of them, little-endian
float32). quant/ggufref_test.go compares quant.Dequantize bit for bit.
"""
import os
import numpy as np
from gguf import quants, GGMLQuantizationType as T

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "quant", "testdata", "ggufref")
# type: (block bytes, offsets of the F16 scale fields, blocks)
FMT = {
    "Q4_0": (18, [0], 8), "Q4_1": (20, [0, 2], 8), "Q5_0": (22, [0], 8),
    "Q5_1": (24, [0, 2], 8), "Q8_0": (34, [0], 8),
    "Q2_K": (84, [80, 82], 4), "Q3_K": (110, [108], 4), "Q4_K": (144, [0, 2], 4),
    "Q5_K": (176, [0, 2], 4), "Q6_K": (210, [208], 4),
}
ODD = np.array([0.0, -0.0, 5.96e-8, 6.1e-5, 65504.0, -0.75], dtype=np.float16)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(7)
    for name, (bb, offs, nb) in FMT.items():
        raw = rng.integers(0, 256, size=(nb, bb), dtype=np.uint8)
        for o in offs:
            v = (rng.random(nb) * 0.02 - 0.01).astype(np.float16)
            v[0] = ODD[rng.integers(len(ODD))]
            raw[:, o:o + 2] = v.view(np.uint8).reshape(nb, 2)
        y = quants.dequantize(raw.reshape(-1), getattr(T, name)).astype("<f4").reshape(-1)
        raw.tofile(os.path.join(OUT, name + ".bin"))
        y.tofile(os.path.join(OUT, name + ".f32"))
        print(name, nb, "blocks", y.size, "values")


if __name__ == "__main__":
    main()

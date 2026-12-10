#!/usr/bin/env python3
"""LTX-2.3's temporal two-stage recipe (half the frames at half the frame
rate, the x2 temporal latent upsampler, three refinement steps at the full
rate) against diffusers, for TestLTX23TemporalTwoStageRealMatchesDiffusers:
ref_ltx2_23_real.py in mode "temporal" (its docstring lists the environment
and the outputs).

    python -I scripts/verify/ref_ltx2_23_tup_real.py <out_dir> [repo or folder]
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_ltx2_23_real  # noqa: E402

ref_ltx2_23_real.main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "diffusers/LTX-2.3-Distilled-Diffusers",
                      "temporal")

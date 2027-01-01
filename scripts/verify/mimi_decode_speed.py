#!/usr/bin/env python3
"""Times transformers' Mimi decode (codes to audio) and encode on the CPU
with kyutai/mimi's shapes and random weights, for models/mimi_speed_test.go.

    python scripts/verify/mimi_decode_speed.py [threads] [seconds] [codebooks]

No download: MimiModel(MimiConfig()) is randomly initialised. Prints the
best of 3 timed runs after one warm-up, as the Go test does.
"""
import sys, time, torch
from transformers import MimiConfig, MimiModel

threads = int(sys.argv[1]) if len(sys.argv) > 1 else 1
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
ncb = int(sys.argv[3]) if len(sys.argv) > 3 else 32
torch.set_num_threads(threads)
torch.manual_seed(0)
cfg = MimiConfig()
model = MimiModel(cfg).eval()
T = int(secs * cfg.frame_rate)
codes = torch.randint(0, cfg.codebook_size, (1, ncb, T))
best = float("inf")
with torch.inference_mode():
    for i in range(4):
        t0 = time.perf_counter()
        out = model.decode(codes).audio_values
        d = time.perf_counter() - t0
        if i > 0:
            best = min(best, d)
print(f"torch {torch.__version__} Mimi decode {T} frames x {ncb} codebooks -> {tuple(out.shape)}, "
      f"{threads} threads: best of 3 {best:.3f} s")
# The encoder on a random signal of the same length.
wav = 0.3 * (2 * torch.rand(1, 1, out.shape[-1]) - 1)
best = float("inf")
with torch.inference_mode():
    for i in range(4):
        t0 = time.perf_counter()
        enc = model.encode(wav, num_quantizers=ncb).audio_codes
        d = time.perf_counter() - t0
        if i > 0:
            best = min(best, d)
print(f"torch Mimi encode {wav.shape[-1]} samples -> {tuple(enc.shape)}, {threads} threads: best of 3 {best:.3f} s")

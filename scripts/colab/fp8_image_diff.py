#!/usr/bin/env python3
"""Summarises gpu_batch.sh fp8img: per run the step time and peak memory
(TestFP8ImageRealCUDA's <name>.json, nvidia-smi's peaks.txt), and the mean /
max pixel difference and PSNR of each FP8 image against the BF16 one (and
diffusers' for Z-Image), all [0, 1] floats (3, H, W).

    python3 scripts/colab/fp8_image_diff.py /content/logs/fp8img
"""
import json, math, os, sys
import numpy as np

d = sys.argv[1]
peaks = {}
if os.path.exists(os.path.join(d, "peaks.txt")):
    for line in open(os.path.join(d, "peaks.txt")):
        p = line.split()
        peaks[p[0]] = p[3]


def img(name):
    f = os.path.join(d, name + ".f32")
    return np.fromfile(f, dtype="<f4") if os.path.exists(f) else None


def cmp(a, b):
    diff = np.abs(a.astype(np.float64) - b)
    mse = float((diff ** 2).mean())
    return diff.mean(), diff.max(), (10 * math.log10(1 / mse) if mse > 0 else float("inf"))


print("| run | load s | s / step | peak in steps (GiB) | nvidia-smi peak (MiB) |")
print("|---|---|---|---|---|")
for f in sorted(os.listdir(d)):
    if f.endswith(".json") and not f.endswith("-ref.json"):
        r = json.load(open(os.path.join(d, f)))
        n = f[:-5]
        print(f"| {n} | {r['load_s']:.1f} | {r['step_s']:.2f} | {r['peak_step_mem_gib']:.2f} | {peaks.get(n, '')} |")
if "zimage-diffusers" in peaks:
    print(f"| zimage-diffusers | | (see zimage-diffusers.log) | | {peaks['zimage-diffusers']} |")
print()
ref = None
rp = os.path.join(d, "zimage-ref.json")
if os.path.exists(rp):
    ref = np.array(json.load(open(rp))["image"], dtype=np.float64)
pairs = [("zimage-fp8", "zimage-bf16"), ("zimage-bf16", "diffusers"), ("zimage-fp8", "diffusers"),
         ("flux3-fp8", "flux3-bf16"), ("flux3-fp8-f32", "flux3-bf16"), ("flux3-fp8-f32", "flux3-fp8")]
print("| image | against | mean abs diff | max | PSNR dB |")
print("|---|---|---|---|---|")
for a, b in pairs:
    x = img(a)
    y = ref if b == "diffusers" else img(b)
    if x is None or y is None or len(x) != len(y):
        continue
    m, mx, p = cmp(x, y)
    print(f"| {a} | {b} | {m:.4f} | {mx:.3f} | {p:.1f} |")

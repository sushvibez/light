# Desktop checks and profiling (RTX 5060 Ti 16 GB)

Run from the repo root after `git pull && go build -o bin/light ./cmd/light`.
Run one item at a time (each loads several GB). Paste back the lines named
under **Send back**. `LIGHT_TIMINGS=1` prints one `timing <phase> ... dev-peak`
line per phase.

## 0. Free memory first

```
pkill -f -i chatgpt; free -g; nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```
Close GoLand / browsers you don't need: more free RAM keeps checkpoints in
the page cache, so reloads don't re-read the NVMe.

## 1. FLUX.2 klein-4B, FP8 transformer + FP8 encoder (session)

```
python scripts/verify/make_flux2_encoder_fp8_real.py black-forest-labs/FLUX.2-klein-4B ~/ck/klein-te-fp8   # once
LIGHT_TIMINGS=1 bin/light image -device gpu -mixed16 -transformer ~/ck/klein-fp8 \
  -text-encoder ~/ck/klein-te-fp8 -o out/k4.png black-forest-labs/FLUX.2-klein-4B
```
Type the same prompt twice, then a different one, then `/q`.

Expect: banner `keeping text encoder (gpu, FP8) + transformer (gpu, FP8) loaded`;
~8–9 s per image after the first; second prompt prints `reusing prompt embeddings`.

**Send back:** banner, the `timing` lines of images 2–3, any `oom-retry` > 0.

## 2. Z-Image-Turbo, FP8 + FP8 (session)

```
python scripts/verify/make_zimage_fp8_real.py Tongyi-MAI/Z-Image-Turbo ~/ck/zimage-fp8          # once, downloads 24.6 GB
python scripts/verify/make_flux2_encoder_fp8_real.py Tongyi-MAI/Z-Image-Turbo ~/ck/zimage-te-fp8  # once
LIGHT_TIMINGS=1 bin/light image -device gpu -transformer ~/ck/zimage-fp8 -text-encoder ~/ck/zimage-te-fp8 \
  -steps 8 -guidance 0 -o out/zi.png Tongyi-MAI/Z-Image-Turbo
```
Expect: both resident (~9.8 GB). Same three prompts as in 1.

**Send back:** banner, `timing` lines of images 2–3.

## 3. FLUX 3 Image Klein, FP8 + FP8 (session)

```
python scripts/verify/make_flux2_encoder_fp8_real.py black-forest-labs/flux-3-image-klein ~/ck/flux3-te-fp8  # once
LIGHT_TIMINGS=1 bin/light image -device gpu -mixed16 -transformer ~/ck/flux3-klein-fp8 \
  -text-encoder ~/ck/flux3-te-fp8 -o out/f3.png black-forest-labs/flux-3-image-klein
```
Expect: both resident (~8.9 GB); ~41–43 s per image at 16 steps (52.8 s one-shot before).

**Send back:** banner, `timing` lines of images 2–3.

## 4. Streamed encoder forced (klein-9B)

```
LIGHT_TIMINGS=1 bin/light image -device gpu -mixed16 -stream-encoder -transformer ~/ck/klein9b-fp8 \
  -text-encoder ~/ck/klein9b-te-fp8 -o out/k9.png black-forest-labs/FLUX.2-klein-9B
```
**Send back:** the `encode` line for a new prompt (expect 1–3 s) and `dev-peak`.

## 5. Profiling: where a denoising step goes

`LIGHT_PROFILE_GPU=1` traces the second denoising step and prints the top
kernels by GPU time. One-shot runs, one per model:

```
LIGHT_PROFILE_GPU=1 LIGHT_TIMINGS=1 bin/light image -device gpu -mixed16 -steps 4 \
  -transformer ~/ck/klein9b-fp8 -text-encoder ~/ck/klein9b-te-fp8 -o out/p-k9.png \
  black-forest-labs/FLUX.2-klein-9B "a red fox in snow" 2> prof-k9.txt

LIGHT_PROFILE_GPU=1 LIGHT_TIMINGS=1 bin/light image -device gpu -mixed16 -steps 4 \
  -transformer ~/ck/flux3-klein-fp8 -text-encoder ~/ck/flux3-te-fp8 -o out/p-f3.png \
  black-forest-labs/flux-3-image-klein "a red fox in snow" 2> prof-f3.txt

# BF16 transformer for comparison (no FP8 dequant in the step)
LIGHT_PROFILE_GPU=1 LIGHT_TIMINGS=1 bin/light image -device gpu -mixed16 -steps 4 \
  -o out/p-k4.png black-forest-labs/FLUX.2-klein-4B "a red fox in snow" 2> prof-k4bf16.txt
```
**Send back:** the three `prof-*.txt` files (the `gpu trace, step 1` table and the `timing` lines).

## 6. Profiling: single ops and bandwidth

```
LIGHT_OPBENCH=1 go test -count=1 -run TestOpBenchCUDA -v ./ops 2>&1 | tee opbench.txt
LIGHT_HEAVY_TESTS=1 go test -count=1 -run TestGEMVBandwidth -v ./ops 2>&1 | tee gemv.txt
go test -count=1 -run TestUploadHtoDBandwidth -v ./tensor 2>&1 | tee upload.txt
nvidia-smi -q | grep -iE "product name|link (gen|width)|max clocks|power limit" | tee gpuinfo.txt
```
`TestOpBenchCUDA` times matmuls, attention and elementwise ops at FLUX
geometry; compare against `docs/image-bench.md` (A100/L4 rows).

**Send back:** `opbench.txt`, `gemv.txt`, `upload.txt`, `gpuinfo.txt`.

## 7. Native sm_120 kernels (optional, needs nvcc)

The shipped PTX targets compute_80 and is JIT-compiled for Blackwell. To test
native code for the 5060 Ti:

```
LIGHT_PTX_ARCH=compute_120 scripts/build_ptx.sh && go build -o bin/light-sm120 ./cmd/light
```
Re-run the klein-9B line from section 5 with `bin/light-sm120` into
`prof-k9-sm120.txt`. Afterwards `git checkout kernels/cuda/ptx` restores the
shipped PTX.

**Send back:** `prof-k9-sm120.txt`.

## 8. Native FP8 and NVFP4 on Blackwell

FP8 weights used to be widened to BF16 before every GEMM, so the FP8 and FP4
tensor cores sat idle. `-native-fp` rounds the activations too and multiplies
the codes. Steps 1 and 2 are done on the RTX 5060 Ti; 3 ran on an RTX PRO 6000
(below), not on the desktop.

1. The CUDA kernels against the CPU ones (seconds, < 1 GB):
```
go test -count=1 -run 'QuantAct|NativeFP' -v ./ops
go test -count=1 -run 'WanNVFP4|MiniMaxH3FusedCUDA' -v ./models
```

2. What each GEMM costs at MiniMax-H3's shapes (~2 GB on the card):
```
LIGHT_NATIVE_FP_BENCH=1 go test -count=1 -run NativeFPBench -v ./ops
```
`-native-fp` is worth it where rounding + native gemm is below `widened`;
q / k / v share one rounding, the two halves of the gated up projection too.

Result (ms, 2026-12-14); rounding + native GEMM is below widened everywhere:

| Layer | BF16 | FP8 widened | FP8 rounding + native | NVFP4 widened | NVFP4 rounding + native |
|---|---|---|---|---|---|
| q / k / v | 15.71 | 16.10 | 0.65 + 4.28 | 17.29 | 0.58 + 2.67 |
| attention out | 15.71 | 16.16 | 0.87 + 4.69 | 17.32 | 0.78 + 2.67 |
| ff up, a slice | 7.83 | 8.41 | 0.12 + 2.35 | 10.83 | 0.05 + 1.59 |
| ff down, a slice | 7.80 | 8.46 | 0.43 + 2.30 | 10.72 | 0.38 + 1.48 |

3. One MiniMax-H3 clip, the same seed four ways. The NVFP4 folder is made once
from the original transformer (a ~66 GB download if it is not cached):
```
bin/light convert -format nvfp4 MiniMaxAI/MiniMax-H3
for f in "-fp8" "-fp8 -native-fp" "-nvfp4" "-nvfp4 -native-fp"; do
  LIGHT_TIMINGS=1 bin/light video -device gpu -bf16 $f -width 672 -height 384 -seconds 5 -seed 7 \
    -o "out/h3$(echo $f | tr -d ' ').mp4" MiniMaxAI/MiniMax-H3 "a red fox runs through snow"
done
```
**Send back:** the per-step times, `dev-peak`, and whether the four clips look
alike.

**RTX PRO 6000, 96 GB (2026-12-14)**, 124 frames, 4-step Turbo LoRA, seed 7.
Seconds; `dev-peak` in GB; PSNR of the frames against the BF16 clip. The FP8
and NVFP4 rows use the FP8 text encoder too, so PSNR includes its effect.

| flags with `-bf16` | step, 672x384 | step, 1344x768 | encode + load | whole run | peak | PSNR, person | PSNR, product |
|---|---|---|---|---|---|---|---|
| (none) | 1.9 | 11.9 | 12.9 to 14.3 | 85 to 87 | 80.8 | | |
| `-fp8` | 1.9 | 11.9 | 8.9 | 81 | 63.1 | 17.1 | not run |
| `-fp8 -native-fp` | 1.5 | 10.4 | 10.0 to 10.1 | 76 | 64.5 | 16.9 | 22.1 |
| `-nvfp4` | 2.1 | 12.0 | 8.6 | 81 | 56.0 | 15.3 | not run |
| `-nvfp4 -native-fp` | 1.3 | 9.5 | 8.6 | 70 to 71 | 57.2 | 15.0 | 15.7 |

(The BF16 runs shared the CPU with `light convert`, so their load and whole-run
times are upper bounds; the steps are not affected visibly.) Video decoding, 15 s,
is the same in every row. PSNR this low means another picture of the same scene,
not noise, and rounding the activations moves it by 0.3 dB or less beyond the
8- or 4-bit weights (the person prompt). The person clips are equally good with
other extras, clothes and lights. In the product clip FP8 native put a malformed
extra letter on the label; NVFP4 native changed the bottle (its lower half grey
instead of amber) and blurred the smallest line of text. One seed a prompt, so
this does not say how often it happens.

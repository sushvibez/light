// Transposed convolution and bilinear upsampling (2026-10-28).
//
// conv_transpose2d_{f32,bf16}: gather per output pixel (no atomics), same
// mapping as kernels/cpu/conv_transpose.go. input (N, Cin, H, W), weight
// (Cin, Cout/g, kH, kW), bias (Cout) or null, output (N, Cout, Hout, Wout).
//
// upsample_bilinear2d_{f32,bf16,f16}: F.interpolate(mode="bilinear") with
// both align_corners modes; source index math in bilinear_src matches
// PyTorch.
//
// Every kernel is an unmangled `extern "C" __global__`; BF16 / F16 variants
// load / store 16 bits and accumulate in F32.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define IDENT(v) (v)

#define CONV_TRANSPOSE2D(NAME, T, TO, FROM)                                                   \
  extern "C" __global__ void NAME(                                                            \
      const T *input, const T *weight, const T *bias, T *output,                              \
      unsigned long N, unsigned long Cin, unsigned long H, unsigned long W,                   \
      unsigned long Cout, unsigned long kH, unsigned long kW,                                 \
      unsigned long Hout, unsigned long Wout,                                                 \
      int sH, int sW, int pH, int pW, int dH, int dW, int groups, int hasBias) {              \
    unsigned long tid = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;                 \
    unsigned long total = N * Cout * Hout * Wout;                                             \
    if (tid >= total) return;                                                                 \
    unsigned long ow = tid % Wout;                                                            \
    unsigned long oh = (tid / Wout) % Hout;                                                   \
    unsigned long co = (tid / (Wout * Hout)) % Cout;                                          \
    unsigned long n = tid / (Cout * Hout * Wout);                                             \
    unsigned long CoutG = Cout / groups, CinG = Cin / groups;                                 \
    unsigned long g = co / CoutG, cog = co % CoutG;                                           \
    float acc = hasBias ? TO(bias[co]) : 0.0f;                                                \
    for (unsigned long ky = 0; ky < kH; ky++) {                                               \
      long num = (long)oh + pH - (long)ky * dH;                                               \
      if (num < 0 || num % sH != 0) continue;                                                 \
      long ih = num / sH;                                                                     \
      if (ih >= (long)H) continue;                                                            \
      for (unsigned long kx = 0; kx < kW; kx++) {                                             \
        long numw = (long)ow + pW - (long)kx * dW;                                            \
        if (numw < 0 || numw % sW != 0) continue;                                             \
        long iw = numw / sW;                                                                  \
        if (iw >= (long)W) continue;                                                          \
        for (unsigned long cig = 0; cig < CinG; cig++) {                                      \
          unsigned long ci = g * CinG + cig;                                                  \
          acc += TO(input[((n * Cin + ci) * H + ih) * W + iw]) *                              \
                 TO(weight[((ci * CoutG + cog) * kH + ky) * kW + kx]);                        \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
    output[tid] = FROM(acc);                                                                  \
  }
CONV_TRANSPOSE2D(conv_transpose2d_f32, float, IDENT, IDENT)
CONV_TRANSPOSE2D(conv_transpose2d_bf16, __nv_bfloat16, __bfloat162float, __float2bfloat16)

// conv_transpose2d_tiled_f32: conv_transpose2d_f32 (groups 1, dilation 1) as
// a tiled implicit GEMM, with every output's arithmetic unchanged: its bias,
// then one fused multiply-add per tap and input channel, taps in the same
// order (ky, then kx, ascending; the ones that do not land are skipped) and
// the input channels ascending within a tap. So the result is the same bit
// for bit; only the loads are shared.
//
// The outputs of one phase (oh + pH) mod sH, (ow + pW) mod sW take the same
// taps. A block holds CT_TM · 16 outputs of one phase of one image and
// CT_TN · 16 output channels; each thread CT_TM x CT_TN of them. Grid: x the
// phase's output tiles, y the channel tiles, z image x phase.
#define CT_TM 8
#define CT_TN 8
#define CT_KC 8
#define CT_BM (CT_TM * 16)
#define CT_BN (CT_TN * 16)

extern "C" __global__ void __launch_bounds__(256) conv_transpose2d_tiled_f32(
    const float *__restrict__ input, const float *__restrict__ weight, const float *__restrict__ bias,
    float *__restrict__ output, int Cin, int H, int W, int Cout, int kH, int kW, int Hout, int Wout,
    int sH, int sW, int pH, int pW, int hasBias) {
  __shared__ float As[CT_KC][CT_BM];
  __shared__ float Bs[CT_KC][CT_BN];
  const int phases = sH * sW;
  const int n = blockIdx.z / phases, phase = blockIdx.z % phases;
  // The phase's first output row / column and how many it has.
  const int oh0 = phase / sW, ow0 = phase % sW;
  if (oh0 >= Hout || ow0 >= Wout) return;
  const int Hp = (Hout - oh0 + sH - 1) / sH, Wp = (Wout - ow0 + sW - 1) / sW;
  const int pix0 = blockIdx.x * CT_BM;
  if (pix0 >= Hp * Wp) return;
  const int co0 = blockIdx.y * CT_BN;
  const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  // The taps that land on this phase: ky = (oh0 + pH) mod sH + t·sH.
  const int ry = (oh0 + pH) % sH, rx = (ow0 + pW) % sW;

  float acc[CT_TM][CT_TN];
  int ohs[CT_TM], ows[CT_TM];
#pragma unroll
  for (int i = 0; i < CT_TM; i++) {
    const int p = pix0 + ty + 16 * i;
    ohs[i] = p < Hp * Wp ? oh0 + (p / Wp) * sH : -1000000;
    ows[i] = p < Hp * Wp ? ow0 + (p % Wp) * sW : -1000000;
#pragma unroll
    for (int j = 0; j < CT_TN; j++) {
      const int co = co0 + tx + 16 * j;
      acc[i][j] = hasBias && co < Cout ? bias[co] : 0.0f;
    }
  }
  // The pixels this thread loads (the same four every chunk).
  int lp[CT_KC * CT_BM / 256], lk[CT_KC * CT_BM / 256], loh[CT_KC * CT_BM / 256], low[CT_KC * CT_BM / 256];
#pragma unroll
  for (int e = 0; e < CT_KC * CT_BM / 256; e++) {
    const int idx = tid + 256 * e;
    lk[e] = idx / CT_BM;
    lp[e] = idx % CT_BM;
    const int p = pix0 + lp[e];
    loh[e] = p < Hp * Wp ? oh0 + (p / Wp) * sH : -1000000;
    low[e] = p < Hp * Wp ? ow0 + (p % Wp) * sW : -1000000;
  }
  const long long plane = (long long)H * W;
  const float *inN = input + (long long)n * Cin * plane;

  for (int ky = ry; ky < kH; ky += sH) {
    for (int kx = rx; kx < kW; kx += sW) {
      // Which of this thread's outputs the tap lands on.
      bool valid[CT_TM];
#pragma unroll
      for (int i = 0; i < CT_TM; i++) {
        const int nh = ohs[i] + pH - ky, nw = ows[i] + pW - kx;
        valid[i] = ohs[i] >= 0 && nh >= 0 && nh / sH < H && nw >= 0 && nw / sW < W;
      }
      int lin[CT_KC * CT_BM / 256];
#pragma unroll
      for (int e = 0; e < CT_KC * CT_BM / 256; e++) {
        const int nh = loh[e] + pH - ky, nw = low[e] + pW - kx;
        lin[e] = (loh[e] >= 0 && nh >= 0 && nh / sH < H && nw >= 0 && nw / sW < W) ? (nh / sH) * W + nw / sW : -1;
      }
      for (int c0 = 0; c0 < Cin; c0 += CT_KC) {
        const int kc = min(CT_KC, Cin - c0);
#pragma unroll
        for (int e = 0; e < CT_KC * CT_BM / 256; e++) {
          const int ci = c0 + lk[e];
          As[lk[e]][lp[e]] = (ci < Cin && lin[e] >= 0) ? inN[(long long)ci * plane + lin[e]] : 0.0f;
        }
#pragma unroll
        for (int e = 0; e < CT_KC * CT_BN / 256; e++) {
          const int idx = tid + 256 * e, k = idx / CT_BN, c = idx % CT_BN;
          const int ci = c0 + k, co = co0 + c;
          Bs[k][c] = (ci < Cin && co < Cout) ? weight[(((long long)ci * Cout + co) * kH + ky) * kW + kx] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < kc; k++) {
          float a[CT_TM], b[CT_TN];
#pragma unroll
          for (int i = 0; i < CT_TM; i++) a[i] = As[k][ty + 16 * i];
#pragma unroll
          for (int j = 0; j < CT_TN; j++) b[j] = Bs[k][tx + 16 * j];
#pragma unroll
          for (int i = 0; i < CT_TM; i++) {
            if (!valid[i]) continue;
#pragma unroll
            for (int j = 0; j < CT_TN; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
          }
        }
        __syncthreads();
      }
    }
  }
#pragma unroll
  for (int i = 0; i < CT_TM; i++) {
    if (ohs[i] < 0) continue;
#pragma unroll
    for (int j = 0; j < CT_TN; j++) {
      const int co = co0 + tx + 16 * j;
      if (co < Cout) output[(((long long)n * Cout + co) * Hout + ohs[i]) * Wout + ows[i]] = acc[i][j];
    }
  }
}

__device__ __forceinline__ void bilinear_src(unsigned long d, unsigned long in, unsigned long out,
                                             int align, unsigned long *i0, unsigned long *i1, float *lam) {
  float src = 0.0f;
  if (align) {
    if (out > 1) src = (float)d * (float)(in - 1) / (float)(out - 1);
  } else {
    src = ((float)d + 0.5f) * (float)in / (float)out - 0.5f;
    if (src < 0.0f) src = 0.0f;
  }
  unsigned long a = (unsigned long)floorf(src);
  if (a > in - 1) a = in - 1;
  *i0 = a;
  *i1 = (a + 1 < in) ? a + 1 : in - 1;
  *lam = src - (float)a;
}

#define UPSAMPLE_BILINEAR(NAME, T, TO, FROM)                                                  \
  extern "C" __global__ void NAME(                                                            \
      const T *input, T *output, unsigned long N, unsigned long C,                            \
      unsigned long H, unsigned long W, unsigned long Hout, unsigned long Wout, int align) {  \
    unsigned long tid = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;                 \
    unsigned long total = N * C * Hout * Wout;                                                \
    if (tid >= total) return;                                                                 \
    unsigned long ow = tid % Wout;                                                            \
    unsigned long oh = (tid / Wout) % Hout;                                                   \
    unsigned long nc = tid / (Wout * Hout);                                                   \
    unsigned long h0, h1, w0, w1;                                                             \
    float lh, lw;                                                                             \
    bilinear_src(oh, H, Hout, align, &h0, &h1, &lh);                                          \
    bilinear_src(ow, W, Wout, align, &w0, &w1, &lw);                                          \
    const T *base = input + nc * H * W;                                                       \
    float v = (1.0f - lh) * ((1.0f - lw) * TO(base[h0 * W + w0]) + lw * TO(base[h0 * W + w1])) + \
              lh * ((1.0f - lw) * TO(base[h1 * W + w0]) + lw * TO(base[h1 * W + w1]));         \
    output[tid] = FROM(v);                                                                    \
  }
UPSAMPLE_BILINEAR(upsample_bilinear2d_f32, float, IDENT, IDENT)
UPSAMPLE_BILINEAR(upsample_bilinear2d_bf16, __nv_bfloat16, __bfloat162float, __float2bfloat16)
UPSAMPLE_BILINEAR(upsample_bilinear2d_f16, __half, __half2float, __float2half)

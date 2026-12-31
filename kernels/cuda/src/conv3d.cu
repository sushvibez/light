// Naive 3-D convolution (F32): one thread per output element.
//
//   input  (N, Cin, D, H, W)   weight (Cout, Cin, kD, kH, kW)
//   bias   (Cout,) or null     output (N, Cout, Dout, Hout, Wout)

#include "conv_common.cuh"
#include <cuda_runtime.h>

extern "C" __global__ void conv3d_f32(
    const float *in, const float *w, const float *bias, float *out,
    int N, int Cin, int D, int H, int W,
    int Cout, int kD, int kH, int kW,
    int Dout, int Hout, int Wout,
    int sD, int sH, int sW, int pD, int pH, int pW, int hasBias) {
  unsigned long idx = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long total = (unsigned long)N * Cout * Dout * Hout * Wout;
  if (idx >= total) return;

  int ow = (int)(idx % Wout);
  unsigned long r = idx / Wout;
  int oh = (int)(r % Hout);
  r /= Hout;
  int od = (int)(r % Dout);
  r /= Dout;
  int co = (int)(r % Cout);
  int n = (int)(r / Cout);

  float acc = hasBias ? bias[co] : 0.0f;
  for (int ci = 0; ci < Cin; ci++) {
    const float *inB = in + ((unsigned long)(n * Cin + ci)) * D * H * W;
    const float *wB = w + ((unsigned long)(co * Cin + ci)) * kD * kH * kW;
    for (int kd = 0; kd < kD; kd++) {
      int id = od * sD - pD + kd;
      if (id < 0 || id >= D) continue;
      for (int kh = 0; kh < kH; kh++) {
        int ih = oh * sH - pH + kh;
        if (ih < 0 || ih >= H) continue;
        for (int kw = 0; kw < kW; kw++) {
          int iw = ow * sW - pW + kw;
          if (iw < 0 || iw >= W) continue;
          acc += inB[(id * H + ih) * W + iw] * wB[(kd * kH + kh) * kW + kw];
        }
      }
    }
  }
  out[idx] = acc;
}

// ---- Implicit-GEMM convolution, F32 (Light's own; cuDNN's F32 kernels run
// at a fifth to a third of the card's FMA rate on the VAE / upscaler shapes).
//
// out[n, co, p] = epilogue(sum over (tap, ci) of wt[tap, ci, co] · x[n, ci, at(p, tap)])
//
// x (N, Cin, D, H, W); wt the weight transposed to (taps, Cin, Cout) by
// conv_wt_transpose_f32; out (N, Cout, Do, Ho, Wo) (2-D: D = Do = 1). A block
// computes a BM (Cout) x BN (pixels) tile with 256 threads, 8 x 8 outputs
// each, over K steps of 8 input channels at one filter tap: the tap's offset
// and bounds are worked out once per tap for the one pixel column each
// thread loads. Tiles are double buffered in shared memory. Each output is
// one fmaf chain in (tap, ci) order, F32 throughout (no tensor cores). The
// epilogue is conv_epilogue_f32's (bias, activation, pixel shuffle r for
// 2-D, residual), applied in registers.

// conv_epilogue_f32: what follows a cuDNN convolution run without its bias
// (ops.Conv2dFused, ops.Conv3dFused), in one pass instead of three to five.
// y is (N, C, H, W) (a 3-D convolution's D·H·W as H·W, r = 1); out is
// (N, C/r², H·r, W·r), one thread per element:
//
//   v = y + bias[c]; v = act(v); pixel shuffle by r; v += res
//
// act: 0 none, 1 ReLU, 2 leaky ReLU (alpha), 3 PReLU (slope[c], or
// slope[0] when slopeShared), 4 SiLU. res (optional) has C/r² channels on
// the conv's own grid, nearest-upsampled by r. Each step rounds once (no FMA
// contraction) as the separate kernels do (cudnnAddTensor, relu_f32,
// leaky_relu_f32, prelu_f32, silu_f32, add_f32), so the result is theirs bit
// for bit. With r = 1, out may be y (in place).
extern "C" __global__ void conv_epilogue_f32(const float *y, const float *bias, const float *slope, const float *res,
                                            float *out, long long N, long long C, long long H, long long W, int r,
                                            int act, float alpha, int slopeShared) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * C * H * W) return;
  // Element (n, c, p) of y, p a pixel of the conv grid.
  const long long p = i % (H * W), c = (i / (H * W)) % C, n = i / (H * W * C);
  conv_store(out, res, conv_epi(y[i], (int)c, bias, slope, act, alpha, slopeShared), n, (int)c, p, (int)C, H * W,
             (int)H, (int)W, r);
}

template <int BM, int BN, int TM>
static __device__ __forceinline__ void conv_igemm_body(
    const float *__restrict__ x, const float *__restrict__ wt, const float *__restrict__ bias,
    const float *__restrict__ slope, const float *__restrict__ res, float *__restrict__ out, int Cin, int D, int H,
    int W, int Cout, int kD, int kH, int kW, int Do, int Ho, int Wo, int sD, int sH, int sW, int pD, int pH, int pW,
    int dD, int dH, int dW, int r, int act, float alpha, int slopeShared) {
  constexpr int BK = 8, TM2 = TM / 2;
  constexpr int NTX = BN / 8, NTY = BM / TM;
  static_assert(NTX * NTY == 256 && NTY * TM == BM && TM % 2 == 0, "256 threads, TM x 8 outputs each");
  constexpr int A_PER = BM * BK / 256, B_PER = BN * BK / 256, BKSTEP = 256 / BN;
  __shared__ __align__(16) float As[2][BK][BM];
  __shared__ __align__(16) float Bs[2][BK][BN];

  const int t = threadIdx.x;
  const long long n = blockIdx.z;
  const int m0 = blockIdx.y * BM;
  const long long P = (long long)Do * Ho * Wo;
  const long long p0 = (long long)blockIdx.x * BN;
  const long long HW = (long long)H * W, DHW = HW * D;
  const float *xn = x + n * Cin * DHW;

  // This thread's pixel column for the B tile.
  const int bcol = t % BN, bkk0 = t / BN;
  const long long pb = p0 + bcol;
  const bool pin = pb < P;
  int od = 0, oh = 0, ow = 0;
  if (pin) {
    ow = (int)(pb % Wo);
    const long long q = pb / Wo;
    oh = (int)(q % Ho);
    od = (int)(q / Ho);
  }
  const int id0 = od * sD - pD, ih0 = oh * sH - pH, iw0 = ow * sW - pW;

  const int nCB = (Cin + BK - 1) / BK;
  const int iters = kD * kH * kW * nCB;
  int tap = 0, cb = 0, kd = 0, kh = 0, kw = 0;
  bool tapOK = false;
  long long tapOff = 0;
  float ra[A_PER], rb[B_PER];

  auto setTap = [&]() {
    const int zd = id0 + kd * dD, zh = ih0 + kh * dH, zw = iw0 + kw * dW;
    tapOK = pin && zd >= 0 && zd < D && zh >= 0 && zh < H && zw >= 0 && zw < W;
    tapOff = (long long)zd * HW + (long long)zh * W + zw;
  };
  auto loadTile = [&]() {
    const int ci0 = cb * BK;
#pragma unroll
    for (int j = 0; j < A_PER; j++) {
      const int e = t + 256 * j, kk = e / BM, m = e % BM, ci = ci0 + kk, co = m0 + m;
      ra[j] = (ci < Cin && co < Cout) ? __ldg(&wt[((long long)tap * Cin + ci) * Cout + co]) : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < B_PER; j++) {
      const int ci = ci0 + bkk0 + BKSTEP * j;
      rb[j] = (tapOK && ci < Cin) ? __ldg(&xn[(long long)ci * DHW + tapOff]) : 0.0f;
    }
  };
  auto storeTile = [&](int buf) {
#pragma unroll
    for (int j = 0; j < A_PER; j++) {
      const int e = t + 256 * j;
      As[buf][e / BM][e % BM] = ra[j];
    }
#pragma unroll
    for (int j = 0; j < B_PER; j++) Bs[buf][bkk0 + BKSTEP * j][bcol] = rb[j];
  };
  auto advance = [&]() {
    if (++cb == nCB) {
      cb = 0;
      tap++;
      if (++kw == kW) {
        kw = 0;
        if (++kh == kH) {
          kh = 0;
          ++kd;
        }
      }
      setTap();
    }
  };

  setTap();
  loadTile();
  storeTile(0);
  __syncthreads();

  float acc[TM][8];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
  const int tx = t % NTX, ty = t / NTX;

  for (int it = 0; it < iters; it++) {
    const int buf = it & 1;
    const bool more = it + 1 < iters;
    if (more) {
      advance();
      loadTile();
    }
#pragma unroll
    for (int kk = 0; kk < BK; kk++) {
      float a[TM];
      if constexpr (TM == 8) {
        const float4 a0 = *reinterpret_cast<const float4 *>(&As[buf][kk][ty * 4]);
        const float4 a1 = *reinterpret_cast<const float4 *>(&As[buf][kk][BM / 2 + ty * 4]);
        a[0] = a0.x, a[1] = a0.y, a[2] = a0.z, a[3] = a0.w, a[4] = a1.x, a[5] = a1.y, a[6] = a1.z, a[7] = a1.w;
      } else {
#pragma unroll
        for (int i = 0; i < TM2; i++) a[i] = As[buf][kk][ty * TM2 + i], a[TM2 + i] = As[buf][kk][BM / 2 + ty * TM2 + i];
      }
      const float4 b0 = *reinterpret_cast<const float4 *>(&Bs[buf][kk][tx * 4]);
      const float4 b1 = *reinterpret_cast<const float4 *>(&Bs[buf][kk][BN / 2 + tx * 4]);
      const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    if (more) storeTile(buf ^ 1);
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; i++) {
    const int co = m0 + (i < TM2 ? ty * TM2 + i : BM / 2 + ty * TM2 + i - TM2);
    if (co >= Cout) continue;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const long long p = p0 + (j < 4 ? tx * 4 + j : BN / 2 + tx * 4 + j - 4);
      if (p >= P) continue;
      conv_out1(out, res, bias, slope, act, alpha, slopeShared, acc[i][j], n, co, p, Cout, P, Ho, Wo, r);
    }
  }
}

#define CONV_IGEMM(NAME, BM, BN, TM, MINB)                                                                         \
  extern "C" __global__ void __launch_bounds__(256, MINB)                                                          \
      NAME(const float *x, const float *wt, const float *bias, const float *slope, const float *res, float *out,   \
           int Cin, int D, int H, int W, int Cout, int kD, int kH, int kW, int Do, int Ho, int Wo, int sD, int sH, \
           int sW, int pD, int pH, int pW, int dD, int dH, int dW, int r, int act, float alpha, int slopeShared) { \
    conv_igemm_body<BM, BN, TM>(x, wt, bias, slope, res, out, Cin, D, H, W, Cout, kD, kH, kW, Do, Ho, Wo, sD, sH, sW, \
                            pD, pH, pW, dD, dH, dW, r, act, alpha, slopeShared);                                 \
  }
CONV_IGEMM(conv_igemm_f32_128x128, 128, 128, 8, 2)
CONV_IGEMM(conv_igemm_f32_64x256, 64, 256, 8, 2)
CONV_IGEMM(conv_igemm_f32_96x128, 96, 128, 6, 2)

// conv_wt_transpose_f32: w (Cout, Cin, taps) to wt (taps, Cin, Cout).
extern "C" __global__ void conv_wt_transpose_f32(const float *w, float *wt, long long Cout, long long Cin,
                                                long long taps) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Cout * Cin * taps) return;
  const long long co = i % Cout, ci = (i / Cout) % Cin, tap = i / (Cout * Cin);
  wt[i] = w[(co * Cin + ci) * taps + tap];
}

// conv_smallc_f32: conv_smallc_body (conv_common.cuh) in F32.
#define CONV_SMALLC(NAME, KH, KW)                                                                                  \
  extern "C" __global__ void __launch_bounds__(256)                                                                \
      NAME(const float *x, const float *w, const float *bias, const float *slope, const float *res, float *out,    \
           int Cin, int D, int H, int W, int Cout, int kD, int kH, int kW, int Do, int Ho, int Wo, int pD, int pH, \
           int pW, int act, float alpha, int slopeShared) {                                                       \
    conv_smallc_body<float, float, KH, KW>(x, w, bias, slope, res, out, Cin, D, H, W, Cout, kD, kH, kW, Do, Ho, Wo, pD, \
                             pH, pW, act, alpha, slopeShared);                                                        \
  }
CONV_SMALLC(conv_smallc_f32, 0, 0)
CONV_SMALLC(conv_smallc3_f32, 3, 3)

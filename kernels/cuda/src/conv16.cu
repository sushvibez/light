// Light's 16-bit (BF16, F16) convolutions on tensor cores, with the F32
// kernels' fused epilogues (conv_common.cuh). Ampere and newer only (the
// m16n8k16 mma): the loader leaves this module out of the compute_75 set,
// and Turing keeps cuDNN / the F32 route.
//
// out[n, co, p] = epilogue(sum over (tap, ci) of w[co, ci, tap] · x[n, ci, at(p, tap)])
//
// x (N, Cin, D, H, W) 16-bit; wt the weight transposed to (taps, Cout, CinP)
// by conv_wt16_transpose, CinP = Cin rounded up to 32 with zeros; out
// (N, Cout, Do, Ho, Wo) (2-D: D = Do = 1) in 16-bit or F32 (the _o32
// kernels: a 16-bit convolution between F32 activations, the bias, slopes
// and residual F32 too). A block computes a BM (Cout) x BN (pixels) tile
// with 8 warps (2 x 4, each BM/2 x BN/4), over K steps of 32 input channels
// at one filter tap: the tap's offset and bounds are worked out once per tap
// for the one pixel column each thread loads, 4 channels at a time packed
// into one 8-byte shared store. Both tiles are K-contiguous, double
// buffered in shared memory and fed to mma.sync m16n8k16 by ldmatrix.
// Products accumulate in F32; the epilogue (bias,
// activation, pixel shuffle, residual) runs in F32 on the accumulator and
// the output is rounded once.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

static __device__ __forceinline__ float conv_f(__nv_bfloat16 v) { return __bfloat162float(v); }
static __device__ __forceinline__ float conv_f(__half v) { return __half2float(v); }
static __device__ __forceinline__ void conv_put(__nv_bfloat16 *p, float v) { *p = __float2bfloat16_rn(v); }
static __device__ __forceinline__ void conv_put(__half *p, float v) { *p = __float2half_rn(v); }

#include "conv_common.cuh"

// conv16_put2 stores two adjacent outputs (p 4- / 8-byte aligned), each
// rounded once as conv_put rounds it.
static __device__ __forceinline__ void conv16_put2(__nv_bfloat16 *p, float a, float b) {
  __nv_bfloat162 v;
  v.x = __float2bfloat16_rn(a), v.y = __float2bfloat16_rn(b);
  *reinterpret_cast<__nv_bfloat162 *>(p) = v;
}
static __device__ __forceinline__ void conv16_put2(__half *p, float a, float b) {
  __half2 v;
  v.x = __float2half_rn(a), v.y = __float2half_rn(b);
  *reinterpret_cast<__half2 *>(p) = v;
}
static __device__ __forceinline__ void conv16_put2(float *p, float a, float b) {
  *reinterpret_cast<float2 *>(p) = make_float2(a, b);
}

template <typename T> struct conv16_mma;
template <> struct conv16_mma<__nv_bfloat16> {
  static __device__ __forceinline__ void run(float *d, const unsigned *a, const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
};
template <> struct conv16_mma<__half> {
  static __device__ __forceinline__ void run(float *d, const unsigned *a, const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
};

// Four 8x8 b16 matrices from shared memory: lane l supplies the address of
// row l % 8 of matrix l / 8; r[i] gets matrix i's fragment.
static __device__ __forceinline__ void conv16_ldm4(unsigned *r, const void *p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

template <typename T, typename O, int BM, int BN>
static __device__ __forceinline__ void conv16_body(
    const T *__restrict__ x, const T *__restrict__ wt, const O *__restrict__ bias, const O *__restrict__ slope,
    const O *__restrict__ res, O *__restrict__ out, int Cin, int D, int H, int W, int Cout, int kD, int kH, int kW,
    int Do, int Ho, int Wo, int sD, int sH, int sW, int pD, int pH, int pW, int dD, int dH, int dW, int r, int act,
    float alpha, int slopeShared, int CinP) {
  constexpr int BK = 32, KP = BK + 8; // padded rows: ldmatrix without bank conflicts
  constexpr int WM = BM / 2, WN = BN / 4, MT = WM / 16, NT = WN / 8;
  static_assert(WM % 16 == 0 && WN % 16 == 0, "warp tile of whole m16 / n16 steps");
  constexpr int A_CH = BM * BK / 8, A_PER = (A_CH + 255) / 256; // 16-byte chunks of the A tile
  // B: each thread loads B_PER quads of 4 channels of one pixel, quads
  // bkk0, bkk0 + QSTEP, ... of the step's 8.
  constexpr int QSTEP = 256 / BN, B_PER = (BK / 4) / QSTEP;
  static_assert(256 % BN == 0 && B_PER * QSTEP * 4 == BK, "BN divides the 256 threads");
  __shared__ __align__(16) unsigned short As[2][BM][KP];
  __shared__ __align__(16) unsigned short Bs[2][BN][KP];

  const int t = threadIdx.x, lane = t % 32, warp = t / 32, wm = warp / 4, wn = warp % 4;
  const long long n = blockIdx.z;
  const int m0 = blockIdx.y * BM;
  const long long P = (long long)Do * Ho * Wo;
  const long long p0 = (long long)blockIdx.x * BN;
  const long long HW = (long long)H * W, DHW = HW * D;
  const unsigned short *xn = reinterpret_cast<const unsigned short *>(x) + n * Cin * DHW;
  const unsigned short *wq = reinterpret_cast<const unsigned short *>(wt);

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

  const int nCB = CinP / BK;
  const int iters = kD * kH * kW * nCB;
  int tap = 0, cb = 0, kd = 0, kh = 0, kw = 0;
  bool tapOK = false;
  long long tapOff = 0;
  uint4 ra[A_PER];
  uint2 rb[B_PER];

  auto setTap = [&]() {
    const int zd = id0 + kd * dD, zh = ih0 + kh * dH, zw = iw0 + kw * dW;
    tapOK = pin && zd >= 0 && zd < D && zh >= 0 && zh < H && zw >= 0 && zw < W;
    tapOff = (long long)zd * HW + (long long)zh * W + zw;
  };
  auto loadTile = [&]() {
    const int ci0 = cb * BK;
#pragma unroll
    for (int j = 0; j < A_PER; j++) {
      const int e = t + 256 * j, m = e / (BK / 8), kc = (e % (BK / 8)) * 8, co = m0 + m;
      ra[j] = make_uint4(0, 0, 0, 0);
      if (e < A_CH && co < Cout)
        ra[j] = __ldg(reinterpret_cast<const uint4 *>(&wq[((long long)tap * Cout + co) * CinP + ci0 + kc]));
    }
#pragma unroll
    for (int j = 0; j < B_PER; j++) {
      const int c4 = ci0 + (bkk0 + QSTEP * j) * 4;
      unsigned v[4];
#pragma unroll
      for (int q = 0; q < 4; q++)
        v[q] = (tapOK && c4 + q < Cin) ? __ldg(&xn[(long long)(c4 + q) * DHW + tapOff]) : 0u;
      rb[j] = make_uint2(v[0] | v[1] << 16, v[2] | v[3] << 16);
    }
  };
  auto storeTile = [&](int buf) {
#pragma unroll
    for (int j = 0; j < A_PER; j++) {
      const int e = t + 256 * j;
      if (e < A_CH) *reinterpret_cast<uint4 *>(&As[buf][e / (BK / 8)][(e % (BK / 8)) * 8]) = ra[j];
    }
#pragma unroll
    for (int j = 0; j < B_PER; j++) *reinterpret_cast<uint2 *>(&Bs[buf][bcol][(bkk0 + QSTEP * j) * 4]) = rb[j];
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

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int k = 0; k < 4; k++) acc[i][j][k] = 0.0f;

  for (int it = 0; it < iters; it++) {
    const int buf = it & 1;
    const bool more = it + 1 < iters;
    if (more) {
      advance();
      loadTile();
    }
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      unsigned a[MT][4], b[NT][2];
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
        conv16_ldm4(a[mt], &As[buf][wm * WM + mt * 16 + lane % 16][ks + (lane / 16) * 8]);
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        unsigned q[4];
        conv16_ldm4(q, &Bs[buf][wn * WN + nt * 8 + lane % 8 + (lane >> 4) * 8][ks + ((lane >> 3) & 1) * 8]);
        b[nt][0] = q[0], b[nt][1] = q[1], b[nt + 1][0] = q[2], b[nt + 1][1] = q[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) conv16_mma<T>::run(acc[mt][nt], a[mt], b[nt]);
    }
    if (more) storeTile(buf ^ 1);
    __syncthreads();
  }

  // Accumulator i of an m16n8 tile: row lane / 4 (+ 8 for i >= 2), column
  // 2 (lane % 4) + i % 2.
  if (r == 1 && P % 2 == 0) {
    // No shuffle: a thread's two columns are adjacent pixels of one
    // output row, even-aligned, stored as one pair (the same arithmetic
    // as conv_out1, inline).
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const int co = m0 + wm * WM + mt * 16 + lane / 4 + i * 4;
        if (co >= Cout) continue;
        const long long ob = (n * Cout + co) * P;
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          const long long p = p0 + wn * WN + nt * 8 + (lane % 4) * 2;
          if (p >= P) continue;
          float v0 = conv_epi(acc[mt][nt][i], co, bias, slope, act, alpha, slopeShared);
          float v1 = conv_epi(acc[mt][nt][i + 1], co, bias, slope, act, alpha, slopeShared);
          if (res) {
            v0 = __fadd_rn(v0, conv_f(res[ob + p]));
            v1 = __fadd_rn(v1, conv_f(res[ob + p + 1]));
          }
          conv16_put2(&out[ob + p], v0, v1);
        }
      }
    return;
  }
#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const int co = m0 + wm * WM + mt * 16 + lane / 4 + i * 4;
      if (co >= Cout) continue;
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const long long p = p0 + wn * WN + nt * 8 + (lane % 4) * 2 + j;
          if (p >= P) continue;
          conv_out1(out, res, bias, slope, act, alpha, slopeShared, acc[mt][nt][i + j], n, co, p, Cout, P, Ho, Wo, r);
        }
    }
}

#define CONV16(NAME, T, O, BM, BN)                                                                                 \
  extern "C" __global__ void __launch_bounds__(256, 2)                                                             \
      NAME(const T *x, const T *wt, const O *bias, const O *slope, const O *res, O *out, int Cin, int D, int H,    \
           int W, int Cout, int kD, int kH, int kW, int Do, int Ho, int Wo, int sD, int sH, int sW, int pD, int pH, \
           int pW, int dD, int dH, int dW, int r, int act, float alpha, int slopeShared, int CinP) {               \
    conv16_body<T, O, BM, BN>(x, wt, bias, slope, res, out, Cin, D, H, W, Cout, kD, kH, kW, Do, Ho, Wo, sD, sH, sW, \
                              pD, pH, pW, dD, dH, dW, r, act, alpha, slopeShared, CinP);                          \
  }
#define CONV16_TILES(SFX, T, O)                                                                                    \
  CONV16(conv_igemm_##SFX##_128x128, T, O, 128, 128)                                                               \
  CONV16(conv_igemm_##SFX##_96x128, T, O, 96, 128)                                                                 \
  CONV16(conv_igemm_##SFX##_64x128, T, O, 64, 128)
CONV16_TILES(bf16, __nv_bfloat16, __nv_bfloat16)
CONV16_TILES(f16, __half, __half)
CONV16_TILES(bf16_o32, __nv_bfloat16, float)
CONV16_TILES(f16_o32, __half, float)

// conv_smallc{,3}_{bf16,f16}_o32: conv_smallc_body (conv_common.cuh) on a
// 16-bit input and weight with an F32 output, bias and residual (an RGB
// head between 16-bit features and an F32 image: one kernel instead of a
// 16-bit convolution, a cast and the epilogue as separate passes).
#define CONV_SMALLC16(NAME, T, KH, KW)                                                                             \
  extern "C" __global__ void __launch_bounds__(256)                                                                \
      NAME(const T *x, const T *w, const float *bias, const float *slope, const float *res, float *out, int Cin,   \
           int D, int H, int W, int Cout, int kD, int kH, int kW, int Do, int Ho, int Wo, int pD, int pH, int pW,  \
           int act, float alpha, int slopeShared) {                                                               \
    conv_smallc_body<T, float, KH, KW>(x, w, bias, slope, res, out, Cin, D, H, W, Cout, kD, kH, kW, Do, Ho, Wo, pD, \
                                       pH, pW, act, alpha, slopeShared);                                          \
  }
CONV_SMALLC16(conv_smallc_bf16_o32, __nv_bfloat16, 0, 0)
CONV_SMALLC16(conv_smallc3_bf16_o32, __nv_bfloat16, 3, 3)
CONV_SMALLC16(conv_smallc_f16_o32, __half, 0, 0)
CONV_SMALLC16(conv_smallc3_f16_o32, __half, 3, 3)

// conv_wt16_transpose: a 16-bit w (Cout, Cin, taps) to wt (taps, Cout,
// CinP), the channels past Cin zero.
extern "C" __global__ void conv_wt16_transpose(const unsigned short *w, unsigned short *wt, long long Cout,
                                              long long Cin, long long taps, long long CinP) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= taps * Cout * CinP) return;
  const long long ci = i % CinP, co = (i / CinP) % Cout, tap = i / (CinP * Cout);
  wt[i] = ci < Cin ? w[(co * Cin + ci) * taps + tap] : (unsigned short)0;
}

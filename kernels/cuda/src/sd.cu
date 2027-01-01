// Stable Diffusion UNet kernels (SD 1.x / SDXL, ControlNet): exact-F32
// FlashAttention for the UNet's head dims on the projections' own
// (B, S, H·D) layout, and the fused GroupNorm / bias / residual passes
// around its convolutions.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ---------------------------------------------------------------------------
// sd_flash_f32_d<D>: softmax(scale · q·Kᵀ) V in exact F32 for head dims D =
// 40, 64, 80, 128 on rows ld floats apart, 64-key tiles (flash_f32_tile.cuh,
// wan_flash_f32 generalised). sd_flash_f32_d128_k32 is the head dim 128 one
// with key tiles of 32: 61.5 KiB of shared memory instead of 86, for GPUs
// that allow 64 KiB a block (Turing).
#include "flash_f32_tile.cuh"

#define SD_FLASH(name, D, BK)                                                                                  \
  extern "C" __global__ void __launch_bounds__(256)                                                            \
      name(const float *Q, const float *K, const float *V, float *O, int Sq, int Sk, int H, long ldq, long ldk, \
           long ldv, float scale_log2) {                                                                       \
    flash_f32_tile<D, BK, float, false, float>(Q, K, V, O, Sq, Sk, H, ldq, ldk, ldv, scale_log2, 0, 0);        \
  }
SD_FLASH(sd_flash_f32_d40, 40, 64)
SD_FLASH(sd_flash_f32_d64, 64, 64)
SD_FLASH(sd_flash_f32_d80, 80, 64)
SD_FLASH(sd_flash_f32_d128, 128, 64)
SD_FLASH(sd_flash_f32_d128_k32, 128, 32)

// ---------------------------------------------------------------------------
// GroupNorm in three launches with the whole device busy (the old kernel ran
// one block per (n, group): 32 blocks at batch 1): sd_gn_stats sums a
// split of each group's contiguous (C/G)·HW span of x (+ a per-(n, c) bias
// cb, e.g. a conv bias plus the time embedding) shifted by the group's first
// value; sd_gn_finalize turns the splits into (mean, rstd) per (n, g);
// sd_gn_apply / sd_gn_apply_t normalise, apply the affine and optionally
// SiLU, writing (N, C, HW) or the transposed token layout (N, HW, C).
//
// The passes read and write F32 or 16-bit values and compute in F32: with
// BF16 weights only the convolutions and GEMMs are 16-bit, the residual
// streams between them stay F32. Names end in the operand types
// (sd_gn_apply_f32_b16: F32 in, BF16 out; a single type: all F32).
typedef __nv_bfloat16 sd_b16;
typedef __half sd_h16;

__device__ __forceinline__ float sd_ld(const float *p, long i) { return p[i]; }
__device__ __forceinline__ float sd_ld(const sd_b16 *p, long i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ float sd_ld(const sd_h16 *p, long i) { return __half2float(p[i]); }
__device__ __forceinline__ void sd_st(float *p, long i, float v) { p[i] = v; }
__device__ __forceinline__ void sd_st(sd_b16 *p, long i, float v) { p[i] = __float2bfloat16(v); }
__device__ __forceinline__ void sd_st(sd_h16 *p, long i, float v) { p[i] = __float2half(v); }

// Four values from element i on (a multiple of 4).
__device__ __forceinline__ float4 sd_ld4(const float *p, long i) { return *reinterpret_cast<const float4 *>(p + i); }
template <class T>
__device__ __forceinline__ float4 sd_ld4(const T *p, long i) {
  const unsigned long long u = *reinterpret_cast<const unsigned long long *>(p + i);
  const T *h = reinterpret_cast<const T *>(&u);
  return make_float4(sd_ld(h, 0), sd_ld(h, 1), sd_ld(h, 2), sd_ld(h, 3));
}
__device__ __forceinline__ void sd_st4(float *p, long i, float4 v) { *reinterpret_cast<float4 *>(p + i) = v; }
template <class T>
__device__ __forceinline__ void sd_st4(T *p, long i, float4 v) {
  unsigned long long u;
  T *h = reinterpret_cast<T *>(&u);
  sd_st(h, 0, v.x), sd_st(h, 1, v.y), sd_st(h, 2, v.z), sd_st(h, 3, v.w);
  *reinterpret_cast<unsigned long long *>(p + i) = u;
}

__device__ __forceinline__ float sd_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

template <class X>
__device__ __forceinline__ void sd_gn_stats_body(const X *x, const float *cb, float *part, int C, int G, int HW, int split) {
  const int ng = blockIdx.x, s = blockIdx.y, n = ng / G, g = ng % G, Cg = C / G;
  const long span = (long)Cg * HW, base = ((long)n * C + (long)g * Cg) * HW;
  const long chunk = ((span / 4 + split - 1) / split) * 4;
  const long lo = s * chunk, hi = min(span, lo + chunk);
  const float shift = sd_ld(x, base) + (cb ? cb[n * C + g * Cg] : 0.f);
  float s1 = 0.f, s2 = 0.f;
  for (long i = lo + 4 * threadIdx.x; i < hi; i += 4 * blockDim.x) {
    float4 v = sd_ld4(x, base + i);
    float b = (cb ? cb[n * C + g * Cg + (int)(i / HW)] : 0.f) - shift;
    float a0 = v.x + b, a1 = v.y + b, a2 = v.z + b, a3 = v.w + b;
    s1 += (a0 + a1) + (a2 + a3);
    s2 += (a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3);
  }
  __shared__ float r1[8], r2[8];
  s1 = sd_warp_sum(s1);
  s2 = sd_warp_sum(s2);
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) r1[w] = s1, r2[w] = s2;
  __syncthreads();
  if (threadIdx.x == 0) {
    float a = 0.f, b = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) a += r1[i], b += r2[i];
    part[((long)ng * split + s) * 2] = a;
    part[((long)ng * split + s) * 2 + 1] = b;
  }
}

#define SD_GN_STATS(NAME, X)                                                                                         \
  extern "C" __global__ void __launch_bounds__(256)                                                                  \
      sd_gn_stats_##NAME(const X *x, const float *cb, float *part, int C, int G, int HW, int split) {                \
    sd_gn_stats_body<X>(x, cb, part, C, G, HW, split);                                                               \
  }
SD_GN_STATS(f32, float)
SD_GN_STATS(b16, sd_b16)
SD_GN_STATS(h16, sd_h16)

// stats (N·G, 2): mean, rstd.
template <class X>
__device__ __forceinline__ void sd_gn_finalize_body(const X *x, const float *cb, const float *part, float *stats, int NG,
                                                    int C, int G, int HW, int split, float eps) {
  const int ng = blockIdx.x * blockDim.x + threadIdx.x;
  if (ng >= NG) return;
  const int n = ng / G, g = ng % G, Cg = C / G;
  const float shift = sd_ld(x, ((long)n * C + (long)g * Cg) * HW) + (cb ? cb[n * C + g * Cg] : 0.f);
  double s1 = 0, s2 = 0;
  for (int s = 0; s < split; s++) s1 += part[((long)ng * split + s) * 2], s2 += part[((long)ng * split + s) * 2 + 1];
  const double M = (double)Cg * HW, m = s1 / M;
  double var = s2 / M - m * m;
  if (var < 0) var = 0;
  stats[2 * ng] = (float)(shift + m);
  stats[2 * ng + 1] = (float)(1.0 / sqrt(var + (double)eps));
}

#define SD_GN_FINALIZE(NAME, X)                                                                                      \
  extern "C" __global__ void sd_gn_finalize_##NAME(const X *x, const float *cb, const float *part, float *stats,     \
                                                   int NG, int C, int G, int HW, int split, float eps) {             \
    sd_gn_finalize_body<X>(x, cb, part, stats, NG, C, G, HW, split, eps);                                            \
  }
SD_GN_FINALIZE(f32, float)
SD_GN_FINALIZE(b16, sd_b16)
SD_GN_FINALIZE(h16, sd_h16)

__device__ __forceinline__ float sd_silu(float v) { return v / (1.f + expf(-v)); }

// (N, C, HW) out; grid.x over float4s of all N·C·HW.
template <class X, class Y>
__device__ __forceinline__ void sd_gn_apply_body(const X *x, const float *cb, const float *stats, const float *gamma,
                                                 const float *beta, Y *out, long total4, int C, int G, int HW, int silu) {
  const long i4 = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i4 >= total4) return;
  const long e = i4 * 4, nc = e / HW;
  const int c = (int)(nc % C), n = (int)(nc / C), ng = n * G + c / (C / G);
  const float m = stats[2 * ng], r = stats[2 * ng + 1];
  const float sc = r * gamma[c], sh = beta[c] - (m - (cb ? cb[n * C + c] : 0.f)) * sc;
  float4 v = sd_ld4(x, e);
  v.x = fmaf(v.x, sc, sh);
  v.y = fmaf(v.y, sc, sh);
  v.z = fmaf(v.z, sc, sh);
  v.w = fmaf(v.w, sc, sh);
  if (silu) v.x = sd_silu(v.x), v.y = sd_silu(v.y), v.z = sd_silu(v.z), v.w = sd_silu(v.w);
  sd_st4(out, e, v);
}

#define SD_GN_APPLY(NAME, X, Y)                                                                                      \
  extern "C" __global__ void sd_gn_apply_##NAME(const X *x, const float *cb, const float *stats, const float *gamma, \
                                                const float *beta, Y *out, long total4, int C, int G, int HW,        \
                                                int silu) {                                                          \
    sd_gn_apply_body<X, Y>(x, cb, stats, gamma, beta, out, total4, C, G, HW, silu);                                  \
  }
SD_GN_APPLY(f32, float, float)
SD_GN_APPLY(f32_b16, float, sd_b16)
SD_GN_APPLY(f32_h16, float, sd_h16)
SD_GN_APPLY(b16_b16, sd_b16, sd_b16)
SD_GN_APPLY(h16_h16, sd_h16, sd_h16)

// Transposed: out (N, HW, C). Block (32, 8) per 32 x 32 tile of (c, s);
// grid (ceil(HW / 32), ceil(C / 32), N).
template <class Y>
__device__ __forceinline__ void sd_gn_apply_t_body(const float *x, const float *cb, const float *stats, const float *gamma,
                                                   const float *beta, Y *out, int C, int G, int HW, int silu) {
  __shared__ float tile[32][33];
  const int n = blockIdx.z, c0 = blockIdx.y * 32, s0 = blockIdx.x * 32, Cg = C / G;
  for (int j = threadIdx.y; j < 32; j += 8) {
    int c = c0 + j, s = s0 + threadIdx.x;
    float v = 0.f;
    if (c < C && s < HW) {
      int ng = n * G + c / Cg;
      float sc = stats[2 * ng + 1] * gamma[c];
      float sh = beta[c] - (stats[2 * ng] - (cb ? cb[n * C + c] : 0.f)) * sc;
      v = fmaf(x[((long)n * C + c) * HW + s], sc, sh);
      if (silu) v = sd_silu(v);
    }
    tile[j][threadIdx.x] = v;
  }
  __syncthreads();
  for (int j = threadIdx.y; j < 32; j += 8) {
    int s = s0 + j, c = c0 + threadIdx.x;
    if (c < C && s < HW) sd_st(out, ((long)n * HW + s) * C + c, tile[threadIdx.x][j]);
  }
}

#define SD_GN_APPLY_T(NAME, Y)                                                                                       \
  extern "C" __global__ void sd_gn_apply_t_##NAME(const float *x, const float *cb, const float *stats,               \
                                                  const float *gamma, const float *beta, Y *out, int C, int G,       \
                                                  int HW, int silu) {                                                \
    sd_gn_apply_t_body<Y>(x, cb, stats, gamma, beta, out, C, G, HW, silu);                                           \
  }
SD_GN_APPLY_T(f32, float)
SD_GN_APPLY_T(f32_b16, sd_b16)
SD_GN_APPLY_T(f32_h16, sd_h16)

// out = a + b1[c] (+ b2[c]) (+ res), all (N, C, HW); float4s.
template <class A, class R>
__device__ __forceinline__ void sd_bias_res_body(const A *a, const float *b1, const float *b2, const R *res, float *out,
                                                 long total4, int C, int HW) {
  const long i4 = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i4 >= total4) return;
  const long e = i4 * 4;
  const int c = (int)((e / HW) % C);
  const float b = (b1 ? b1[c] : 0.f) + (b2 ? b2[c] : 0.f);
  float4 v = sd_ld4(a, e);
  v.x += b, v.y += b, v.z += b, v.w += b;
  if (res) {
    float4 r = sd_ld4(res, e);
    v.x += r.x, v.y += r.y, v.z += r.z, v.w += r.w;
  }
  sd_st4(out, e, v);
}

// Names: a, res.
#define SD_BIAS_RES(NAME, A, R)                                                                                      \
  extern "C" __global__ void sd_bias_res_##NAME(const A *a, const float *b1, const float *b2, const R *res,          \
                                                float *out, long total4, int C, int HW) {                            \
    sd_bias_res_body<A, R>(a, b1, b2, res, out, total4, C, HW);                                                      \
  }
SD_BIAS_RES(f32, float, float)
SD_BIAS_RES(b16_f32, sd_b16, float)
SD_BIAS_RES(b16_b16, sd_b16, sd_b16)
SD_BIAS_RES(h16_f32, sd_h16, float)
SD_BIAS_RES(h16_h16, sd_h16, sd_h16)

// out = ReLU(a + b[c] (+ res)), all of one type (N, C, HW): the end of a tiny
// autoencoder's convolution. Launched as sd_bias_res.
#define SD_BIAS_RELU(NAME, T)                                                                                        \
  extern "C" __global__ void sd_bias_relu_##NAME(const T *a, const float *b, const T *res, T *out, long total4,      \
                                                 int C, int HW) {                                                    \
    const long i4 = (long)blockIdx.x * blockDim.x + threadIdx.x;                                                     \
    if (i4 >= total4) return;                                                                                        \
    const long e = i4 * 4;                                                                                           \
    const float bc = b ? b[(int)((e / HW) % C)] : 0.f;                                                               \
    float4 v = sd_ld4(a, e);                                                                                         \
    float4 r = res ? sd_ld4(res, e) : make_float4(0.f, 0.f, 0.f, 0.f);                                               \
    sd_st4(out, e, make_float4(fmaxf(v.x + bc + r.x, 0.f), fmaxf(v.y + bc + r.y, 0.f), fmaxf(v.z + bc + r.z, 0.f),   \
                               fmaxf(v.w + bc + r.w, 0.f)));                                                         \
  }
SD_BIAS_RELU(f32, float)
SD_BIAS_RELU(b16, sd_b16)
SD_BIAS_RELU(h16, sd_h16)

// out (N, C, HW) = h (N, HW, C)ᵀ + bias[c] + res (N, C, HW). Block (32, 8),
// grid (ceil(HW / 32), ceil(C / 32), N).
template <class T>
__device__ __forceinline__ void sd_tok_res_body(const T *h, const float *bias, const float *res, float *out, int C, int HW) {
  __shared__ float tile[32][33];
  const int n = blockIdx.z, c0 = blockIdx.y * 32, s0 = blockIdx.x * 32;
  for (int j = threadIdx.y; j < 32; j += 8) {
    int s = s0 + j, c = c0 + threadIdx.x;
    tile[j][threadIdx.x] = c < C && s < HW ? sd_ld(h, ((long)n * HW + s) * C + c) + (bias ? bias[c] : 0.f) : 0.f;
  }
  __syncthreads();
  for (int j = threadIdx.y; j < 32; j += 8) {
    int c = c0 + j, s = s0 + threadIdx.x;
    if (c < C && s < HW) {
      long o = ((long)n * C + c) * HW + s;
      out[o] = tile[threadIdx.x][j] + res[o];
    }
  }
}

#define SD_TOK_RES(NAME, T)                                                                                          \
  extern "C" __global__ void sd_tok_res_##NAME(const T *h, const float *bias, const float *res, float *out, int C,   \
                                               int HW) {                                                             \
    sd_tok_res_body<T>(h, bias, res, out, C, HW);                                                                    \
  }
SD_TOK_RES(f32, float)
SD_TOK_RES(b16, sd_b16)
SD_TOK_RES(h16, sd_h16)

// Residual + LayerNorm over rows of C <= 1280 (one warp per row, the row in
// registers, exact two-pass variance): xo = x (+ h) (+ hb), y = LN(xo)·w + b
// when w is set. xo may be x (in place) or null.
#define SD_LN_MAX 40
template <class X, class T>
__device__ __forceinline__ void sd_res_ln_body(const X *x, const T *h, const float *hb, const float *w, const float *b,
                                               float *xo, T *y, int rows, int C, float eps) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  const long o = (long)row * C;
  float v[SD_LN_MAX];
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < SD_LN_MAX; j++) {
    int c = j * 32 + lane;
    v[j] = 0.f;
    if (c < C) {
      float t = sd_ld(x, o + c);
      if (h) t += sd_ld(h, o + c);
      if (hb) t += hb[c];
      v[j] = t;
      s += t;
    }
  }
  const float mean = sd_warp_sum(s) / C;
  float q = 0.f;
#pragma unroll
  for (int j = 0; j < SD_LN_MAX; j++) {
    int c = j * 32 + lane;
    if (c < C) {
      float d = v[j] - mean;
      q += d * d;
    }
  }
  const float rstd = rsqrtf(sd_warp_sum(q) / C + eps);
#pragma unroll
  for (int j = 0; j < SD_LN_MAX; j++) {
    int c = j * 32 + lane;
    if (c < C) {
      if (xo) xo[o + c] = v[j];
      if (w) sd_st(y, o + c, (v[j] - mean) * rstd * w[c] + b[c]);
    }
  }
}

// Names: x, then h and y. xo is F32.
#define SD_RES_LN(NAME, X, T)                                                                                        \
  extern "C" __global__ void __launch_bounds__(256)                                                                  \
      sd_res_ln_##NAME(const X *x, const T *h, const float *hb, const float *w, const float *b, float *xo, T *y,     \
                       int rows, int C, float eps) {                                                                 \
    sd_res_ln_body<X, T>(x, h, hb, w, b, xo, y, rows, C, eps);                                                       \
  }
SD_RES_LN(f32, float, float)
SD_RES_LN(f32_b16, float, sd_b16)
SD_RES_LN(b16_b16, sd_b16, sd_b16)
SD_RES_LN(f32_h16, float, sd_h16)
SD_RES_LN(h16_h16, sd_h16, sd_h16)

// GEGLU with the projection's bias: out (rows, I) = (y[:, :I] + b[:I]) ·
// GELU(y[:, I:] + b[I:]) with the exact (erf) GELU, as diffusers' GEGLU.
template <class T>
__device__ __forceinline__ void sd_geglu_body(const T *yv, const float *bias, T *out, long rows, int I) {
  const long i4 = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i4 >= rows * (I / 4)) return;
  const long r = i4 / (I / 4);
  const int c = (int)(i4 % (I / 4)) * 4;
  float4 hv = sd_ld4(yv, r * 2 * I + c);
  float4 gv = sd_ld4(yv, r * 2 * I + I + c);
  float hh[4] = {hv.x, hv.y, hv.z, hv.w}, gg[4] = {gv.x, gv.y, gv.z, gv.w}, oo[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    float a = hh[k] + bias[c + k], g = gg[k] + bias[I + c + k];
    oo[k] = a * (0.5f * g * (1.f + erff(g * 0.70710678118654752f)));
  }
  sd_st4(out, r * I + c, make_float4(oo[0], oo[1], oo[2], oo[3]));
}

#define SD_GEGLU(NAME, T)                                                                                            \
  extern "C" __global__ void sd_geglu_##NAME(const T *yv, const float *bias, T *out, long rows, int I) {             \
    sd_geglu_body<T>(yv, bias, out, rows, I);                                                                        \
  }
SD_GEGLU(f32, float)
SD_GEGLU(b16, sd_b16)
SD_GEGLU(h16, sd_h16)

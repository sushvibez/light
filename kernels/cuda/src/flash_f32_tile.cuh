// FlashAttention in F32 arithmetic on CUDA cores, register-blocked (sd.cu's
// sd_flash_f32_d<D>, flash_attn_sm75.cu's 16-bit kernels at head dims 64 and
// 128).
//
// softmax(scale · q·Kᵀ) V with F32 FMAs and an online softmax (nothing of the
// (Sq, Sk) scores in memory) for head dims D = 40, 64, 80, 128 (padded to DP,
// a multiple of 16, in shared memory), on rows ld elements apart: q row s of
// batch b at Q + (b·Sq + s)·ldq + h·D (so q / k / v may be column slices of
// one fused projection, (B, S, H, D) or, with H = 1, (B·H, S, D)), out
// (B, Sq, H·D) contiguous. A block (256 threads, 16 x 16) owns 64 query rows
// of one (batch, head): Q staged once in shared memory, then K and V tiles of
// BK keys in turn through one buffer (each fetched into registers a phase
// ahead). Thread (tx, ty) computes the scores of rows ty + 16i and keys
// tx + 16j (i < 4, j < BK / 16) from float4 shared loads, keeps the rows'
// running max / sum, writes its probabilities to shared memory and
// accumulates output rows ty + 16i, columns tx + 16c.
//
// In is float, or unsigned short for 16-bit inputs (BF16, or FP16 with F16)
// widened to F32 as they are staged; OutT is float or __half. causal masks key
// j > query i + prior (prior: keys cached before the first query).
//
// Dynamic shared memory: ((64 + BK)·(DP + 4) + 64·(BK + 16)) floats.

#pragma once
#include <cuda_fp16.h>

#define SF_BQ 64

__device__ __forceinline__ float4 sf_load4(const float *p, bool) { return *reinterpret_cast<const float4 *>(p); }

__device__ __forceinline__ float sf_widen(unsigned u, bool f16) {
  return f16 ? __half2float(__ushort_as_half((unsigned short)u)) : __uint_as_float(u << 16);
}

// Four consecutive 16-bit values at p (8-byte aligned) as F32.
__device__ __forceinline__ float4 sf_load4(const unsigned short *p, bool f16) {
  uint2 w = *reinterpret_cast<const uint2 *>(p);
  return make_float4(sf_widen(w.x & 0xffff, f16), sf_widen(w.x >> 16, f16), sf_widen(w.y & 0xffff, f16),
                     sf_widen(w.y >> 16, f16));
}

__device__ __forceinline__ void sf_out(float *o, float v) { *o = v; }
__device__ __forceinline__ void sf_out(__half *o, float v) { *o = __float2half_rn(v); }

template <int DP, int BK, typename In, bool F16>
__device__ __forceinline__ void sf_fetch(float4 *reg, const In *base, int k0, int S, long ld, int D, int tid) {
#pragma unroll
  for (int n = 0; n < BK * DP / 1024; n++) {
    int i = tid + 256 * n, r = i / (DP / 4), c = (i % (DP / 4)) * 4;
    reg[n] = k0 + r < S && c < D ? sf_load4(base + (long)(k0 + r) * ld + c, F16) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

template <int DP, int BK>
__device__ __forceinline__ void sf_store(float *KV, const float4 *reg, int tid) {
#pragma unroll
  for (int n = 0; n < BK * DP / 1024; n++) {
    int i = tid + 256 * n, r = i / (DP / 4), c = (i % (DP / 4)) * 4;
    *reinterpret_cast<float4 *>(KV + r * (DP + 4) + c) = reg[n];
  }
}

template <int D, int BK, typename In, bool F16, typename OutT>
__device__ __forceinline__ void flash_f32_tile(const In *Q, const In *K, const In *V, OutT *O, int Sq, int Sk, int H,
                                               long ldq, long ldk, long ldv, float scale_log2, int causal, int prior) {
  constexpr int DP = (D + 15) / 16 * 16, LD = DP + 4, NC = DP / 16, NJ = BK / 16, PLD = BK + 16;
  extern __shared__ float sf_smem[];
  float *Qs = sf_smem, *KV = sf_smem + SF_BQ * LD, *Ps = sf_smem + (SF_BQ + BK) * LD;
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const int q0 = blockIdx.x * SF_BQ;
  const long ldo = (long)H * D;
  const In *Qb = Q + (long)b * Sq * ldq + h * D;
  const In *Kb = K + (long)b * Sk * ldk + h * D;
  const In *Vb = V + (long)b * Sk * ldv + h * D;
  OutT *Ob = O + (long)b * Sq * ldo + h * D;
  for (int i = tid; i < SF_BQ * (DP / 4); i += 256) {
    int r = i / (DP / 4), c = (i % (DP / 4)) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (q0 + r < Sq && c < D) v = sf_load4(Qb + (long)(q0 + r) * ldq + c, F16);
    *reinterpret_cast<float4 *>(Qs + r * LD + c) = v;
  }
  float m[4], l[4], acc[4][NC];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    m[i] = -INFINITY;
    l[i] = 0.f;
#pragma unroll
    for (int c = 0; c < NC; c++) acc[i][c] = 0.f;
  }
  // Causal: no row of the block sees a key past its last row's q0 + 63 + prior.
  const int kEnd = causal ? min(Sk, q0 + SF_BQ + prior) : Sk;
  float4 pre[BK * DP / 1024];
  sf_fetch<DP, BK, In, F16>(pre, Kb, 0, Sk, ldk, D, tid);
  for (int k0 = 0; k0 < kEnd; k0 += BK) {
    __syncthreads();  // the previous V tile is consumed (and Q is staged)
    sf_store<DP, BK>(KV, pre, tid);
    __syncthreads();
    sf_fetch<DP, BK, In, F16>(pre, Vb, k0, Sk, ldv, D, tid);
    float s[4][NJ];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++) s[i][j] = 0.f;
#pragma unroll 2
    for (int d = 0; d < D; d += 4) {
      float4 q[4], k[NJ];
#pragma unroll
      for (int i = 0; i < 4; i++) q[i] = *reinterpret_cast<const float4 *>(Qs + (ty + 16 * i) * LD + d);
#pragma unroll
      for (int j = 0; j < NJ; j++) k[j] = *reinterpret_cast<const float4 *>(KV + (tx + 16 * j) * LD + d);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          s[i][j] = fmaf(q[i].x, k[j].x, s[i][j]);
          s[i][j] = fmaf(q[i].y, k[j].y, s[i][j]);
          s[i][j] = fmaf(q[i].z, k[j].z, s[i][j]);
          s[i][j] = fmaf(q[i].w, k[j].w, s[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float mx = -INFINITY;
      const int last = causal ? q0 + ty + 16 * i + prior : Sk; // the row's last key (causal)
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        const int key = k0 + tx + 16 * j;
        s[i][j] = key < Sk && key <= last ? s[i][j] * scale_log2 : -INFINITY;
        mx = fmaxf(mx, s[i][j]);
      }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      float mn = fmaxf(m[i], mx);
      float corr = exp2f(m[i] - mn);
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        float p = exp2f(s[i][j] - mn);
        sum += p;
        Ps[(ty + 16 * i) * PLD + tx + 16 * j] = p;
      }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      l[i] = l[i] * corr + sum;
      m[i] = mn;
#pragma unroll
      for (int c = 0; c < NC; c++) acc[i][c] *= corr;
    }
    __syncthreads();  // P written, K consumed
    sf_store<DP, BK>(KV, pre, tid);
    __syncthreads();
    if (k0 + BK < kEnd) sf_fetch<DP, BK, In, F16>(pre, Kb, k0 + BK, Sk, ldk, D, tid);
    const int kn = min(BK, kEnd - k0);  // keys past Sk have p = 0 (and V = 0)
#pragma unroll 2
    for (int kk = 0; kk < kn; kk += 4) {
      float4 p[4];
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = *reinterpret_cast<const float4 *>(Ps + (ty + 16 * i) * PLD + kk);
#pragma unroll
      for (int u = 0; u < 4; u++) {
        float v[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) v[c] = KV[(kk + u) * LD + tx + 16 * c];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float pv = u == 0 ? p[i].x : u == 1 ? p[i].y : u == 2 ? p[i].z : p[i].w;
#pragma unroll
          for (int c = 0; c < NC; c++) acc[i][c] = fmaf(pv, v[c], acc[i][c]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int r = q0 + ty + 16 * i;
    if (r >= Sq) continue;
    float inv = l[i] > 0.f ? 1.0f / l[i] : 0.f; // no keys: zeros
    OutT *o = Ob + (long)r * ldo;
#pragma unroll
    for (int c = 0; c < NC; c++)
      if (tx + 16 * c < D) sf_out(o + tx + 16 * c, acc[i][c] * inv);
  }
}

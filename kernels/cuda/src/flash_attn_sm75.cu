// FlashAttention forward for BF16 or FP16 inputs on GPUs without the sm_80
// features flash_attn_bf16.cu needs (Turing, compute capability 7.5: no
// cp.async, no m16n8k16 mma, no BF16 arithmetic). kernels/cuda/flash_attn_bf16.go
// sends flash_attention_bf16 here below 8.0 (LIGHT_FLASH_SM75=1 forces it
// elsewhere, to compare).
//
// The same contract as flash_attn_bf16.cu: Q, K, V are BF16 with an F32 O, or
// all F16, head-major (B, H, S, D) (seq_major 0) or (B, S, H, D) (seq_major
// 1); S query rows attend to Sk key / value rows; scale multiplies the
// scores; causal masks key j > query i + prior (prior: keys cached before the
// first query).
//
// The 16-bit words are widened to F32 as they are staged and everything after
// is F32 FMAs (CUDA cores; the probabilities stay F32, unlike the tensor-core
// kernels, which round them to 16 bits for the P V product).
//
// Head dims 64 and 128 (flash_attn_sm75t_*) run flash_f32_tile.cuh, the
// register-blocked kernel of sd.cu's F32 attention: on a T4, 30 heads over
// 4160 tokens, 3.4 to 3.5 TFLOP/s at head dim 64 and 3.2 at 128, against
// 2.6 and 1.8 for the F32 FlashAttention of the same shapes.
//
// Head dim 256 (whose query tile would not fit in Turing's shared memory)
// runs fa75_body: a group of G = D / 32 adjacent threads shares a query row,
// each thread holding 32 of its dimensions (8 float4s, interleaved so a
// warp's shared-memory reads of one key fall in distinct banks) of the scaled
// query and of the accumulator; a score is the group's partial dots summed by
// shuffles. A block of 256 threads owns 256 / G query rows of one batch-head
// and stages BK = 4096 / D keys and values at a time in shared memory as F32
// (32 KiB), the next tile's 16-bit words fetched into registers while this
// one is used; the online softmax rescales once per 8 keys. ptxas gives it
// 146 registers on sm_75 (one block an SM) and no spills; capping them at
// 128 or 80 for more blocks spills and runs slower. 1.6 TFLOP/s causal on a
// T4 (8 heads over 16,384 tokens).

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define FA75_THREADS 256
#define FA75_TILE 4096 // floats of K (and of V) a block stages: BK * D
#define FA75_KB 8      // keys per online-softmax step

__device__ __forceinline__ float fa75_widen(unsigned short u, bool f16) {
  return f16 ? __half2float(__ushort_as_half(u)) : __uint_as_float((unsigned)u << 16);
}

// Four consecutive 16-bit values at p (8-byte aligned) as F32.
__device__ __forceinline__ float4 fa75_load4(const unsigned short *p, bool f16) {
  uint2 w = *reinterpret_cast<const uint2 *>(p);
  return make_float4(fa75_widen(w.x & 0xffff, f16), fa75_widen(w.x >> 16, f16), fa75_widen(w.y & 0xffff, f16),
                     fa75_widen(w.y >> 16, f16));
}

__device__ __forceinline__ void fa75_store4(float *o, float4 v) { *reinterpret_cast<float4 *>(o) = v; }

__device__ __forceinline__ void fa75_store4(__half *o, float4 v) {
  __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
  uint2 w;
  w.x = *reinterpret_cast<unsigned *>(&a);
  w.y = *reinterpret_cast<unsigned *>(&b);
  *reinterpret_cast<uint2 *>(o) = w;
}

template <int D, bool F16, typename OutT>
__device__ __forceinline__ void fa75_body(const unsigned short *Q, const unsigned short *K, const unsigned short *V,
                                          OutT *O, int S, int Sk, int H, int seq_major, float scale, int causal,
                                          int prior) {
  constexpr int G = D / 32;               // threads a query row
  constexpr int ROWS = FA75_THREADS / G;  // query rows a block
  constexpr int BK = FA75_TILE / D;       // keys a tile
  constexpr int NV = 8;                   // float4s a thread holds: dims 4 * (g + G * i) .. + 3
  __shared__ __align__(16) float sK[FA75_TILE];
  __shared__ __align__(16) float sV[FA75_TILE];

  const int tid = threadIdx.x, g = tid % G;
  const int bh = blockIdx.y;
  const int row = blockIdx.x * ROWS + tid / G;
  const long ld = seq_major ? (long)H * D : D;
  const long base = seq_major ? ((long)(bh / H) * S * H + bh % H) * D : (long)bh * S * D;
  const long kbase = seq_major ? ((long)(bh / H) * Sk * H + bh % H) * D : (long)bh * Sk * D;
  const bool active = row < S;

  // The query in log2 units: exp2 of the scores is exp of the scaled scores.
  const float sl = scale * 1.4426950408889634f;
  float4 q[NV], acc[NV];
#pragma unroll
  for (int i = 0; i < NV; i++) {
    float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active) x = fa75_load4(Q + base + row * ld + 4 * (g + G * i), F16);
    q[i] = make_float4(x.x * sl, x.y * sl, x.z * sl, x.w * sl);
    acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  float m = -1e30f, l = 0.f;
  const int lastKey = row + prior; // the last key this row sees, causal

  int kEnd = Sk;
  if (causal) kEnd = min(Sk, (int)(blockIdx.x + 1) * ROWS + prior);
  // Each thread moves NL groups of four K and four V values a tile, fetched
  // into registers one tile ahead: element e = tid + 256 n is key e / (D / 4),
  // dims 4 (e % (D / 4)) .. + 3.
  constexpr int NL = FA75_TILE / 4 / FA75_THREADS;
  uint2 rk[NL], rv[NL];
  auto fetch = [&](int k0) {
#pragma unroll
    for (int n = 0; n < NL; n++) {
      int e = tid + FA75_THREADS * n, kk = e / (D / 4), dd = 4 * (e % (D / 4));
      rk[n] = rv[n] = make_uint2(0u, 0u);
      if (k0 + kk < Sk) {
        long off = kbase + (long)(k0 + kk) * ld + dd;
        rk[n] = *reinterpret_cast<const uint2 *>(K + off);
        rv[n] = *reinterpret_cast<const uint2 *>(V + off);
      }
    }
  };
  auto widen4 = [&](uint2 w) {
    return make_float4(fa75_widen(w.x & 0xffff, F16), fa75_widen(w.x >> 16, F16), fa75_widen(w.y & 0xffff, F16),
                       fa75_widen(w.y >> 16, F16));
  };
  if (kEnd > 0) fetch(0);
  for (int k0 = 0; k0 < kEnd; k0 += BK) {
    __syncthreads(); // the previous tile is consumed
#pragma unroll
    for (int n = 0; n < NL; n++) {
      int e = tid + FA75_THREADS * n;
      fa75_store4(sK + 4 * e, widen4(rk[n])); // key e / (D / 4), dims 4 (e % (D / 4)): offset 4e
      fa75_store4(sV + 4 * e, widen4(rv[n]));
    }
    __syncthreads();
    if (k0 + BK < kEnd) fetch(k0 + BK);
    const int jEnd = min(BK, kEnd - k0);
    for (int j0 = 0; j0 < jEnd; j0 += FA75_KB) {
      float s[FA75_KB];
#pragma unroll
      for (int u = 0; u < FA75_KB; u++) {
        const float *kr = sK + (j0 + u) * D;
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < NV; i++) {
          float4 kv = *reinterpret_cast<const float4 *>(kr + 4 * (g + G * i));
          d = fmaf(q[i].x, kv.x, d);
          d = fmaf(q[i].y, kv.y, d);
          d = fmaf(q[i].z, kv.z, d);
          d = fmaf(q[i].w, kv.w, d);
        }
#pragma unroll
        for (int off = 1; off < G; off <<= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
        const int key = k0 + j0 + u;
        s[u] = (j0 + u < jEnd && key < Sk && (!causal || key <= lastKey)) ? d : -INFINITY;
      }
      float mnew = m;
#pragma unroll
      for (int u = 0; u < FA75_KB; u++) mnew = fmaxf(mnew, s[u]);
      const float corr = exp2f(m - mnew);
      l *= corr;
#pragma unroll
      for (int i = 0; i < NV; i++) {
        acc[i].x *= corr;
        acc[i].y *= corr;
        acc[i].z *= corr;
        acc[i].w *= corr;
      }
#pragma unroll
      for (int u = 0; u < FA75_KB; u++) {
        const float p = exp2f(s[u] - mnew);
        l += p;
        const float *vr = sV + (j0 + u) * D;
#pragma unroll
        for (int i = 0; i < NV; i++) {
          float4 vv = *reinterpret_cast<const float4 *>(vr + 4 * (g + G * i));
          acc[i].x = fmaf(p, vv.x, acc[i].x);
          acc[i].y = fmaf(p, vv.y, acc[i].y);
          acc[i].z = fmaf(p, vv.z, acc[i].z);
          acc[i].w = fmaf(p, vv.w, acc[i].w);
        }
      }
      m = mnew;
    }
  }
  if (!active) return;
  const float inv = l > 0.f ? 1.f / l : 0.f;
  OutT *o = O + base + row * ld;
#pragma unroll
  for (int i = 0; i < NV; i++)
    fa75_store4(o + 4 * (g + G * i), make_float4(acc[i].x * inv, acc[i].y * inv, acc[i].z * inv, acc[i].w * inv));
}

#define FA75_ENTRY(name, D, F16, OutT)                                                                          \
  extern "C" __global__ void __launch_bounds__(FA75_THREADS)                                                  \
  name(const unsigned short *Q, const unsigned short *K, const unsigned short *V, OutT *O, int S, int Sk, int H, \
       int seq_major, float scale, int causal, int prior) {                                                   \
    fa75_body<D, F16, OutT>(Q, K, V, O, S, Sk, H, seq_major, scale, causal, prior);                           \
  }

FA75_ENTRY(flash_attn_sm75_bf16_d256, 256, false, float)
FA75_ENTRY(flash_attn_sm75_f16_d256, 256, true, __half)

// Head dims 64 and 128: flash_f32_tile.cuh's register-blocked kernel (sd.cu's
// F32 one) on the 16-bit inputs, 64 query rows a block. ld is the rows'
// distance (H·D for (B, S, H, D), D with H = 1 for (B·H, S, D)); dynamic shared
// memory 54 KiB (head dim 64, 64-key tiles) or 61.5 KiB (128, 32-key tiles).
#include "flash_f32_tile.cuh"

#define FA75T_ENTRY(name, D, BK, F16, OutT)                                                                      \
  extern "C" __global__ void __launch_bounds__(256)                                                             \
  name(const unsigned short *Q, const unsigned short *K, const unsigned short *V, OutT *O, int S, int Sk, int H,  \
       long ld, float scale_log2, int causal, int prior) {                                                      \
    flash_f32_tile<D, BK, unsigned short, F16, OutT>(Q, K, V, O, S, Sk, H, ld, ld, ld, scale_log2, causal, prior); \
  }

FA75T_ENTRY(flash_attn_sm75t_bf16_d64, 64, 64, false, float)
FA75T_ENTRY(flash_attn_sm75t_bf16_d128, 128, 32, false, float)
FA75T_ENTRY(flash_attn_sm75t_f16_d64, 64, 64, true, __half)
FA75T_ENTRY(flash_attn_sm75t_f16_d128, 128, 32, true, __half)

// NVFP4 routed experts (ops.MoEGemmNVFP4): the grouped expert matmul of
// moe.cu with weights that stay 4-bit on the card.
//
// A stack of E matrices (N, K) is three arrays: codes (E, N, K/2), two E2M1
// values a byte with the even column in the low nibble; scales (E, N, K/16),
// one unsigned E4M3 byte per 16 values; and a row scale (E, N) F32 (the
// checkpoint's per-matrix weight_scale_2). value = e2m1 · scale · rowScale.
//
// Routing as in moe.cu: sortedPairs[i] is the pair id p = token·topk + slot of
// the i-th pair in expert order, sortedExperts[i] its expert, and
//
//   out[p, n] = w(p) · rowScale[e, n] · Σ_k x[row(p), k] · e2m1 · scale
//
// with row(p) = p / topk (one row per token) or p (one per pair), w(p) =
// topkWeights[p] or 1. Two kernels:
//
//   moe_nvfp4_gemv_*  decode (few pairs): one block per pair and 32 rows, a
//                     warp per 4 rows; each lane takes 16-value blocks, its
//                     16 activations in registers for the 4 rows, the codes
//                     (8 bytes) and scale (1 byte) straight from global
//                     memory, products in F32. Memory-bound: the codes are
//                     read once, 4.5 bits a weight.
//   moe_nvfp4_mma_*   prefill: 64 pairs × 64 rows a block, 4 warps of 32 × 32,
//                     K in steps of 32. The weight tile is widened to BF16 in
//                     shared memory (e2m1 · scale is exact in BF16: 2 × 4
//                     significant bits) and multiplied on the tensor cores
//                     (mma.sync m16n8k16, F32 accumulation); the row scale is
//                     applied to the F32 sums. Tiles are handed out per
//                     expert: tiles[e] counts the 64-pair tiles of the experts
//                     before e, so the grid needs no host-side counts.
//
// F32 activations are rounded to BF16 for the tensor cores (as the dense
// BF16 tensor-core GEMMs do for F32 models); the GEMV keeps them in F32.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float nv_e2m1(int c) {
  // 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives: exponent bits 2-1,
  // mantissa bit 0, bias 1, subnormal at exponent 0
  const int ex = (c >> 1) & 3, m = c & 1;
  const float v = ex == 0 ? 0.5f * m : (1.f + 0.5f * m) * (float)(1 << (ex - 1));
  return (c & 8) ? -v : v;
}

// An unsigned E4M3 byte as float: its low 7 bits shifted left by 7 are the
// F16 pattern of value · 2⁻⁸, subnormals included (see fp8_block.cu).
__device__ __forceinline__ float nv_ue4m3(unsigned int b) {
  return __half2float(__ushort_as_half((unsigned short)((b & 0x7Fu) << 7))) * 256.0f;
}

__device__ __forceinline__ void nv_load16(const float *p, float *v) {
  const float4 *q = reinterpret_cast<const float4 *>(p);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float4 f = q[j];
    v[4 * j] = f.x;
    v[4 * j + 1] = f.y;
    v[4 * j + 2] = f.z;
    v[4 * j + 3] = f.w;
  }
}

__device__ __forceinline__ void nv_load16(const __nv_bfloat16 *p, float *v) {
  const uint4 *q = reinterpret_cast<const uint4 *>(p);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    uint4 u = q[j];
    unsigned int w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      v[8 * j + 2 * i] = __uint_as_float(w[i] << 16);
      v[8 * j + 2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
  }
}

__device__ __forceinline__ void nv_store(float *y, long long i, float v) { y[i] = v; }
__device__ __forceinline__ void nv_store(__nv_bfloat16 *y, long long i, float v) { y[i] = __float2bfloat16_rn(v); }

// ---------------------------------------------------------------------------
// Decode.
#define NV_WARPS 8
#define NV_ROWS 4

template <typename T>
__device__ void nvfp4_gemv(const T *x, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                           const long long *pairs, const long long *experts, const float *topkW, T *out,
                           int topk, int sizeM, int N, int K, int rowPerPair) {
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = nv_e2m1(threadIdx.x);
  __syncthreads();
  const long long p = pairs[blockIdx.y];
  if (p < 0 || p >= sizeM) return;
  const long long e = experts[blockIdx.y];
  const long long xr = rowPerPair ? p : p / topk;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * NV_WARPS + warp) * NV_ROWS;
  if (n0 >= N) return;
  const int nb = K >> 4;
  const T *xp = x + xr * (long long)K;
  float acc[NV_ROWS];
#pragma unroll
  for (int r = 0; r < NV_ROWS; r++) acc[r] = 0.f;
  for (int b = lane; b < nb; b += 32) {
    float xv[16];
    nv_load16(xp + 16 * b, xv);
#pragma unroll
    for (int r = 0; r < NV_ROWS; r++) {
      if (n0 + r < N) {
        const long long row = e * N + n0 + r;
        const uint2 c = codes[row * nb + b];
        const float sc = nv_ue4m3(scales[row * nb + b]);
        float part = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          unsigned int v = (c.x >> (8 * j)) & 0xFFu;
          part += lut[v & 15] * xv[2 * j] + lut[v >> 4] * xv[2 * j + 1];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
          unsigned int v = (c.y >> (8 * j)) & 0xFFu;
          part += lut[v & 15] * xv[8 + 2 * j] + lut[v >> 4] * xv[8 + 2 * j + 1];
        }
        acc[r] += part * sc;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < NV_ROWS; r++) {
    float v = acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0 && n0 + r < N) {
      v *= rowScale[e * N + n0 + r];
      if (topkW) v *= topkW[p];
      nv_store(out, p * N + n0 + r, v);
    }
  }
}

extern "C" __global__ void __launch_bounds__(NV_WARPS * 32)
moe_nvfp4_gemv_f32(const float *x, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                   const long long *pairs, const long long *experts, const float *topkW, float *out,
                   int topk, int sizeM, int N, int K, int rowPerPair) {
  nvfp4_gemv<float>(x, codes, scales, rowScale, pairs, experts, topkW, out, topk, sizeM, N, K, rowPerPair);
}

extern "C" __global__ void __launch_bounds__(NV_WARPS * 32)
moe_nvfp4_gemv_bf16(const __nv_bfloat16 *x, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                    const long long *pairs, const long long *experts, const float *topkW, __nv_bfloat16 *out,
                    int topk, int sizeM, int N, int K, int rowPerPair) {
  nvfp4_gemv<__nv_bfloat16>(x, codes, scales, rowScale, pairs, experts, topkW, out, topk, sizeM, N, K, rowPerPair);
}

// ---------------------------------------------------------------------------
// Prefill.
#define NT_BM 64
#define NT_BN 64
#define NT_BK 32
#define NT_LD (NT_BK + 8) // a shared row: 80 bytes, so fragment loads of 8 rows × 4 lanes hit 32 banks

// offsets[0..E] (pairs) and tiles[0..E] (64-pair tiles) from the per-expert
// counts; one thread, E is small.
extern "C" __global__ void moe_nvfp4_offsets(const int *counts, int *offsets, int *tiles, int numExperts) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int acc = 0, t = 0;
  for (int e = 0; e < numExperts; e++) {
    offsets[e] = acc;
    tiles[e] = t;
    acc += counts[e];
    t += (counts[e] + NT_BM - 1) / NT_BM;
  }
  offsets[numExperts] = acc;
  tiles[numExperts] = t;
}

__device__ __forceinline__ void nv_mma(float *c, const unsigned *a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned nv_pack(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned *>(&v);
}

// Eight activations of row r at column k as four packed BF16 pairs.
__device__ __forceinline__ uint4 nv_act8(const float *x, long long at) {
  const float4 *q = reinterpret_cast<const float4 *>(x + at);
  float4 a = q[0], b = q[1];
  return make_uint4(nv_pack(a.x, a.y), nv_pack(a.z, a.w), nv_pack(b.x, b.y), nv_pack(b.z, b.w));
}
__device__ __forceinline__ uint4 nv_act8(const __nv_bfloat16 *x, long long at) {
  return *reinterpret_cast<const uint4 *>(x + at);
}

template <typename T>
__device__ void nvfp4_mma(const T *x, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                          const long long *pairs, const int *offsets, const int *tiles, const float *topkW, T *out,
                          int topk, int sizeM, int N, int K, int rowPerPair, int numExperts) {
  __shared__ __align__(16) unsigned short As[NT_BM][NT_LD];
  __shared__ __align__(16) unsigned short Bs[NT_BN][NT_LD];
  __shared__ long long xRow[NT_BM], pairOf[NT_BM];
  __shared__ float lut[16];
  const int tile = blockIdx.y;
  if (tile >= tiles[numExperts]) return;
  // The expert owning this tile: the last e with tiles[e] <= tile (experts
  // without pairs share their tiles[] value with the next one).
  int lo = 0, hi = numExperts - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (tiles[mid] <= tile) lo = mid;
    else hi = mid - 1;
  }
  const int e = lo;
  const int seg0 = offsets[e] + (tile - tiles[e]) * NT_BM, segEnd = offsets[e + 1];
  const int nBase = blockIdx.x * NT_BN;
  const int tid = threadIdx.x;
  if (tid < NT_BM) {
    long long p = -1, r = -1;
    if (seg0 + tid < segEnd) {
      p = pairs[seg0 + tid];
      if (p >= 0 && p < sizeM) r = rowPerPair ? p : p / topk;
      else p = -1;
    }
    pairOf[tid] = p;
    xRow[tid] = r;
  }
  if (tid < 16) lut[tid] = nv_e2m1(tid);
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int c = 0; c < 4; c++) acc[i][j][c] = 0.f;
  const int nb = K >> 4;
  const long long rowBase = (long long)e * N;
  for (int k0 = 0; k0 < K; k0 += NT_BK) {
    // Activations: 64 rows × 32 columns, 8 at a time.
    for (int c = tid; c < NT_BM * (NT_BK / 8); c += blockDim.x) {
      const int r = c / (NT_BK / 8), q = (c % (NT_BK / 8)) * 8;
      const long long xr = xRow[r];
      uint4 v = make_uint4(0, 0, 0, 0);
      if (xr >= 0 && k0 + q < K) v = nv_act8(x, xr * K + k0 + q);
      *reinterpret_cast<uint4 *>(&As[r][q]) = v;
    }
    // Weights: 64 rows × two 16-value blocks, widened to BF16.
    for (int c = tid; c < NT_BN * (NT_BK / 16); c += blockDim.x) {
      const int r = c / (NT_BK / 16), b = c % (NT_BK / 16);
      const int n = nBase + r, blk = (k0 >> 4) + b;
      unsigned w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      if (n < N && blk < nb) {
        const long long row = rowBase + n;
        const uint2 cw = codes[row * nb + blk];
        const float sc = nv_ue4m3(scales[row * nb + blk]);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          unsigned int v = (cw.x >> (8 * j)) & 0xFFu;
          w[j] = nv_pack(lut[v & 15] * sc, lut[v >> 4] * sc);
          v = (cw.y >> (8 * j)) & 0xFFu;
          w[4 + j] = nv_pack(lut[v & 15] * sc, lut[v >> 4] * sc);
        }
      }
      uint4 *dst = reinterpret_cast<uint4 *>(&Bs[r][16 * b]);
      dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
      dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < NT_BK; kk += 16) {
      unsigned a[2][4], bf[4][2];
#pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        const int r = wm + 16 * mi + g;
        a[mi][0] = *reinterpret_cast<const unsigned *>(&As[r][kk + 2 * t4]);
        a[mi][1] = *reinterpret_cast<const unsigned *>(&As[r + 8][kk + 2 * t4]);
        a[mi][2] = *reinterpret_cast<const unsigned *>(&As[r][kk + 2 * t4 + 8]);
        a[mi][3] = *reinterpret_cast<const unsigned *>(&As[r + 8][kk + 2 * t4 + 8]);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        const int col = wn + 8 * ni + g;
        bf[ni][0] = *reinterpret_cast<const unsigned *>(&Bs[col][kk + 2 * t4]);
        bf[ni][1] = *reinterpret_cast<const unsigned *>(&Bs[col][kk + 2 * t4 + 8]);
      }
#pragma unroll
      for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 4; ni++) nv_mma(acc[mi][ni], a[mi], bf[ni][0], bf[ni][1]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int mi = 0; mi < 2; mi++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int r = wm + 16 * mi + g + 8 * h;
      const long long p = pairOf[r];
      if (p < 0) continue;
      const float w = topkW ? topkW[p] : 1.f;
#pragma unroll
      for (int ni = 0; ni < 4; ni++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
          const int n = nBase + wn + 8 * ni + 2 * t4 + c;
          if (n < N) nv_store(out, p * N + n, acc[mi][ni][2 * h + c] * rowScale[rowBase + n] * w);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
moe_nvfp4_mma_f32(const float *x, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                  const long long *pairs, const int *offsets, const int *tiles, const float *topkW, float *out,
                  int topk, int sizeM, int N, int K, int rowPerPair, int numExperts) {
  nvfp4_mma<float>(x, codes, scales, rowScale, pairs, offsets, tiles, topkW, out, topk, sizeM, N, K, rowPerPair,
                   numExperts);
}

extern "C" __global__ void __launch_bounds__(128)
moe_nvfp4_mma_bf16(const __nv_bfloat16 *x, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                   const long long *pairs, const int *offsets, const int *tiles, const float *topkW,
                   __nv_bfloat16 *out, int topk, int sizeM, int N, int K, int rowPerPair, int numExperts) {
  nvfp4_mma<__nv_bfloat16>(x, codes, scales, rowScale, pairs, offsets, tiles, topkW, out, topk, sizeM, N, K,
                           rowPerPair, numExperts);
}

// ---------------------------------------------------------------------------
// Decode, fused (ops.MoENVFP4SiLU): the routed SwiGLU of a few tokens in two
// launches instead of the GEMV, a narrow, SiLU, a product, the GEMV and topk
// adds. The dot products are the GEMV's (the same lanes, the same order), and
// every value is rounded where the unfused ops round it, so the result is
// theirs.
//
//   moe_nvfp4_swiglu_*  one block per pair p and 32 rows n of the expert's
//                       intermediate: gate row n and up row I + n together,
//                       h[p, n] = silu(gate) · up
//   moe_nvfp4_down_*    one block per token and 32 output rows: the topk
//                       pairs' down rows in slot order, each times its routing
//                       weight, summed: out[t, n]
//
// ids (M,) is the expert of each pair p = token·topk + slot (the router's
// top-k ids, unsorted).

__device__ __forceinline__ float nv_round(float v, const float *) { return v; }
__device__ __forceinline__ float nv_round(float v, const __nv_bfloat16 *) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

// Adds this lane's partial dot products of rows row0 .. row0 + nRows - 1 with
// the activations xp to acc, over the lane's 16-value blocks (as nvfp4_gemv).
template <typename T>
__device__ __forceinline__ void nv_rows(const T *xp, const uint2 *codes, const unsigned char *scales, const float *lut,
                                        long long row0, int nRows, int nb, int lane, float *acc) {
  for (int b = lane; b < nb; b += 32) {
    float xv[16];
    nv_load16(xp + 16 * b, xv);
#pragma unroll
    for (int r = 0; r < NV_ROWS; r++) {
      if (r < nRows) {
        const long long row = row0 + r;
        const uint2 c = codes[row * nb + b];
        const float sc = nv_ue4m3(scales[row * nb + b]);
        float part = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          unsigned int v = (c.x >> (8 * j)) & 0xFFu;
          part += lut[v & 15] * xv[2 * j] + lut[v >> 4] * xv[2 * j + 1];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
          unsigned int v = (c.y >> (8 * j)) & 0xFFu;
          part += lut[v & 15] * xv[8 + 2 * j] + lut[v >> 4] * xv[8 + 2 * j + 1];
        }
        acc[r] += part * sc;
      }
    }
  }
}

__device__ __forceinline__ float nv_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

template <typename T>
__device__ void nvfp4_swiglu(const T *x, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                             const long long *ids, T *out, int topk, int I, int K) {
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = nv_e2m1(threadIdx.x);
  __syncthreads();
  const long long p = blockIdx.y, e = ids[p];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * NV_WARPS + warp) * NV_ROWS;
  if (n0 >= I) return;
  const int nb = K >> 4, nRows = min(NV_ROWS, I - n0), N = 2 * I;
  const T *xp = x + (p / topk) * (long long)K;
  float g[NV_ROWS], u[NV_ROWS];
#pragma unroll
  for (int r = 0; r < NV_ROWS; r++) g[r] = u[r] = 0.f;
  nv_rows(xp, codes, scales, lut, e * N + n0, nRows, nb, lane, g);
  nv_rows(xp, codes, scales, lut, e * N + I + n0, nRows, nb, lane, u);
#pragma unroll
  for (int r = 0; r < NV_ROWS; r++) {
    const float gs = nv_warp_sum(g[r]), us = nv_warp_sum(u[r]);
    if (lane == 0 && r < nRows) {
      const float gv = nv_round(gs * rowScale[e * N + n0 + r], out);
      const float uv = nv_round(us * rowScale[e * N + I + n0 + r], out);
      const float s = nv_round(gv / (1.0f + expf(-gv)), out);
      nv_store(out, p * I + n0 + r, s * uv);
    }
  }
}

extern "C" __global__ void __launch_bounds__(NV_WARPS * 32)
moe_nvfp4_swiglu_f32(const float *x, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                     const long long *ids, float *out, int topk, int I, int K) {
  nvfp4_swiglu<float>(x, codes, scales, rowScale, ids, out, topk, I, K);
}

extern "C" __global__ void __launch_bounds__(NV_WARPS * 32)
moe_nvfp4_swiglu_bf16(const __nv_bfloat16 *x, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                      const long long *ids, __nv_bfloat16 *out, int topk, int I, int K) {
  nvfp4_swiglu<__nv_bfloat16>(x, codes, scales, rowScale, ids, out, topk, I, K);
}

template <typename T>
__device__ void nvfp4_down_sum(const T *h, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                               const long long *ids, const float *w, T *out, int topk, int H, int I) {
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = nv_e2m1(threadIdx.x);
  __syncthreads();
  const long long t = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * NV_WARPS + warp) * NV_ROWS;
  if (n0 >= H) return;
  const int nb = I >> 4, nRows = min(NV_ROWS, H - n0);
  float total[NV_ROWS];
#pragma unroll
  for (int r = 0; r < NV_ROWS; r++) total[r] = 0.f;
  for (int s = 0; s < topk; s++) {
    const long long p = t * topk + s, e = ids[p];
    float acc[NV_ROWS];
#pragma unroll
    for (int r = 0; r < NV_ROWS; r++) acc[r] = 0.f;
    nv_rows(h + p * (long long)I, codes, scales, lut, e * H + n0, nRows, nb, lane, acc);
#pragma unroll
    for (int r = 0; r < NV_ROWS; r++) {
      const float v = nv_round(nv_warp_sum(acc[r]) * rowScale[e * H + n0 + min(r, nRows - 1)] * w[p], out);
      total[r] = s == 0 ? v : nv_round(total[r] + v, out);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < NV_ROWS; r++)
      if (r < nRows) nv_store(out, t * H + n0 + r, total[r]);
  }
}

extern "C" __global__ void __launch_bounds__(NV_WARPS * 32)
moe_nvfp4_down_f32(const float *h, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                   const long long *ids, const float *w, float *out, int topk, int H, int I) {
  nvfp4_down_sum<float>(h, codes, scales, rowScale, ids, w, out, topk, H, I);
}

extern "C" __global__ void __launch_bounds__(NV_WARPS * 32)
moe_nvfp4_down_bf16(const __nv_bfloat16 *h, const uint2 *codes, const unsigned char *scales, const float *rowScale,
                    const long long *ids, const float *w, __nv_bfloat16 *out, int topk, int H, int I) {
  nvfp4_down_sum<__nv_bfloat16>(h, codes, scales, rowScale, ids, w, out, topk, H, I);
}

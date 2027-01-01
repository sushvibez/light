// SageAttention-style 8-bit attention (ops/attn8.go): the statistics and
// in-place rounding of q, k and v, and the attention with INT8 Q K^T and
// F16 P V (attn8.cuh; the E4M3 P V one is attn8_sm89.cu).
//
// q, k, v are BF16 (B, S, H, 128). kernels/cpu/attn8.go does the same
// arithmetic: sums in the same order, correctly rounded divisions (the
// fast-math flags would make them approximate otherwise), so the codes and
// scales are the same on both.
#include "attn8.cuh"

#define A8_CHUNK 1024 // tokens per partial sum of attn8_stats

__device__ __forceinline__ float a8_bf(unsigned short x) { return __uint_as_float((unsigned)x << 16); }

// Partial sums of k and maxima of |v| over A8_CHUNK tokens for each
// channel: grid (chunks, B * H), 128 threads (a channel each); part is
// (chunks, B * H, 256): 128 sums, then 128 maxima.
extern "C" __global__ void __launch_bounds__(128) attn8_stats(const unsigned short *K, const unsigned short *V, float *part, int S, int H) {
  const int bh = blockIdx.y, b = bh / H, h = bh % H, c = threadIdx.x;
  const int s0 = blockIdx.x * A8_CHUNK, s1 = min(S, s0 + A8_CHUNK);
  float sum = 0.f, amax = 0.f;
  for (int s = s0; s < s1; s++) {
    long i = (((long)b * S + s) * H + h) * A8_D + c;
    sum = __fadd_rn(sum, a8_bf(K[i]));
    amax = fmaxf(amax, fabsf(a8_bf(V[i])));
  }
  float *p = part + ((long)blockIdx.x * gridDim.y + bh) * 256;
  p[c] = sum;
  p[128 + c] = amax;
}

// kmean = the sums over S, vs = the maxima / vmax (448 for E4M3, 1 for
// F16); both (B * H, 128). grid B * H, 128 threads.
extern "C" __global__ void __launch_bounds__(128) attn8_stats_final(const float *part, float *kmean, float *vs, int S, int chunks, float vmax) {
  const int bh = blockIdx.x, c = threadIdx.x;
  float sum = 0.f, amax = 0.f;
  for (int i = 0; i < chunks; i++) {
    const float *p = part + ((long)i * gridDim.x + bh) * 256;
    sum = __fadd_rn(sum, p[c]);
    amax = fmaxf(amax, p[128 + c]);
  }
  kmean[bh * A8_D + c] = __fdiv_rn(sum, (float)S);
  vs[bh * A8_D + c] = __fdiv_rn(amax, vmax);
}

// |v| as the nearest E4M3 code (ties to even), saturating at 448
// (native_fp.cu's nf_e4m3), with v's sign.
__device__ __forceinline__ unsigned a8_e4m3s(float v) {
  float a = fabsf(v);
  unsigned c;
  if (a < 0.015625f) {
    c = (unsigned)rintf(a * 512.f);
  } else {
    unsigned u = __float_as_uint(fminf(a, 448.f));
    c = ((u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20) - 960u;
  }
  return c | ((__float_as_uint(v) >> 24) & 0x80u);
}

// Rewrites one token row of one head of q (blockIdx.y 0), k (1) or v (2)
// in place, a warp a row (8 a block, 256 threads): q and k as INT8 codes
// x · 127 / max |x| (k less kmean) in the row's first 128 bytes with the
// scale max |x| / 127 in qs / ks (B * H, Spad); v as v / vs rounded to F16
// (the whole row) or, with fp8, to E4M3 (the first 128 bytes).
extern "C" __global__ void __launch_bounds__(256) attn8_quant(unsigned short *Q, unsigned short *K, unsigned short *V, const float *kmean,
                                                              const float *vs, float *qs, float *ks, int S, int H, int Spad, long rows, int fp8) {
  const int lane = threadIdx.x % 32;
  const long row = (long)blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows) return;
  const int which = blockIdx.y;
  const int h = (int)(row % H);
  const long bs = row / H;
  const int s = (int)(bs % S), bh = (int)(bs / S) * H + h;
  unsigned short *x = (which == 0 ? Q : which == 1 ? K : V) + row * A8_D;
  uint2 raw = reinterpret_cast<const uint2 *>(x)[lane];
  float f[4] = {a8_bf(raw.x & 0xffffu), a8_bf(raw.x >> 16), a8_bf(raw.y & 0xffffu), a8_bf(raw.y >> 16)};
  if (which < 2) {
    if (which == 1) {
#pragma unroll
      for (int i = 0; i < 4; i++) f[i] = __fsub_rn(f[i], kmean[bh * A8_D + 4 * lane + i]);
    }
    float a = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float inv = a > 0.f ? __fdiv_rn(127.f, a) : 0.f;
    unsigned packed = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int q = max(-127, min(127, __float2int_rn(__fmul_rn(f[i], inv))));
      packed |= ((unsigned)q & 0xffu) << (8 * i);
    }
    __syncwarp();
    reinterpret_cast<unsigned *>(x)[lane] = packed;
    if (lane == 0) (which == 0 ? qs : ks)[(long)bh * Spad + s] = __fdiv_rn(a, 127.f);
    return;
  }
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float sv = vs[bh * A8_D + 4 * lane + i];
    y[i] = sv > 0.f ? __fmul_rn(f[i], __fdiv_rn(1.f, sv)) : 0.f;
  }
  if (fp8) {
    unsigned packed = a8_e4m3s(y[0]) | a8_e4m3s(y[1]) << 8 | a8_e4m3s(y[2]) << 16 | a8_e4m3s(y[3]) << 24;
    __syncwarp();
    reinterpret_cast<unsigned *>(x)[lane] = packed;
    return;
  }
  reinterpret_cast<uint2 *>(x)[lane] = make_uint2(a8_h2(y[0], y[1]), a8_h2(y[2], y[3]));
}

// The attention, INT8 Q K^T and F16 P V: grid (ceil(S / 64), B * H), 128
// threads (4 warps of 16 query rows). Dynamic shared memory: one tile
// (26880 bytes) on sm_75, two on sm_80 and newer (cp.async).
#if __CUDA_ARCH__ >= 800
#define A8_STAGES 2
#else
#define A8_STAGES 1
#endif
extern "C" __global__ void __launch_bounds__(128) attn8_f16(const unsigned char *Q, const unsigned char *K, const unsigned char *V,
                                                            const float *qs, const float *ks, const float *vs, float *O, int S,
                                                            int H, int Spad, float sl2) {
  a8_body<false, 4, A8_STAGES>(Q, K, V, qs, ks, vs, O, S, H, Spad, sl2);
}

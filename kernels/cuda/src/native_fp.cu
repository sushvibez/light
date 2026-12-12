// Activations for the FP8 and FP4 tensor-core GEMMs (ops/native_fp.go): the
// rounding of F32 / BF16 values to E4M3 with one scale, or to NVFP4 (E2M1
// with an unsigned E4M3 scale per 16 values and one global scale), entirely
// on the device, and NVFP4 weights widened for a BF16 GEMM.
//
// kernels/cpu/native_fp.go does the same arithmetic, so the codes are equal
// bit for bit: multiplications are by the same rounded constants, and the
// reciprocals are correctly rounded (__frcp_rn) whatever the fast-math flags.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float4 nf_ld4(const float *x, long long i) { return reinterpret_cast<const float4 *>(x)[i]; }
__device__ __forceinline__ float4 nf_ld4(const __nv_bfloat16 *x, long long i) {
  uint2 u = reinterpret_cast<const uint2 *>(x)[i];
  float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&u.x)), b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float nf_max4(float m, float4 v) {
  return fmaxf(fmaxf(m, fabsf(v.x)), fmaxf(fmaxf(fabsf(v.y), fabsf(v.z)), fabsf(v.w)));
}

// |v| as the nearest E4M3 code (ties to even), saturating at 448.
__device__ __forceinline__ unsigned nf_e4m3(float a) {
  if (a < 0.015625f) return (unsigned)rintf(a * 512.f);
  unsigned u = __float_as_uint(fminf(a, 448.f));
  return ((u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20) - 960u;
}
__device__ __forceinline__ float nf_e4m3_value(unsigned c) {
  return c < 8u ? (float)c * 0.001953125f : __uint_as_float((c + 960u) << 20);
}

// *out = *in * mul, or other when in is null or *in is not positive.
extern "C" __global__ void nf_scalar(float *out, const float *in, float mul, float other) {
  if (threadIdx.x == 0) *out = in && *in > 0.f ? *in * mul : other;
}

// *out = max(*out, max |x|) over n values, n a multiple of 16; 256 threads,
// 64 values each.
#define NF_AMAX(name, T) \
  extern "C" __global__ void __launch_bounds__(256) name(const T *x, float *out, long long n) { \
    __shared__ float sh[8]; \
    const long long n4 = n / 4, base = (long long)blockIdx.x * 256 * 16; \
    float m = 0.f; \
    for (int i = 0; i < 16; i++) { \
      long long j = base + i * 256 + threadIdx.x; \
      if (j < n4) m = nf_max4(m, nf_ld4(x, j)); \
    } \
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o)); \
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m; \
    __syncthreads(); \
    if (threadIdx.x == 0) { \
      for (int i = 1; i < 8; i++) m = fmaxf(m, sh[i]); \
      atomicMax(reinterpret_cast<unsigned *>(out), __float_as_uint(m)); \
    } \
  }
NF_AMAX(nf_amax_f32, float)
NF_AMAX(nf_amax_bf16, __nv_bfloat16)

// codes = E4M3(x / *scale), n a multiple of 16; 256 threads, 32 values each.
__device__ __forceinline__ unsigned nf_e4m3s(float v) { return nf_e4m3(fabsf(v)) | ((__float_as_uint(v) >> 24) & 0x80u); }
#define NF_QUANT_F8(name, T) \
  extern "C" __global__ void __launch_bounds__(256) name(const T *x, const float *scale, unsigned *codes, long long n) { \
    const float inv = __frcp_rn(*scale); \
    const long long n4 = n / 4, base = (long long)blockIdx.x * 256 * 8; \
    for (int i = 0; i < 8; i++) { \
      long long j = base + i * 256 + threadIdx.x; \
      if (j >= n4) return; \
      float4 v = nf_ld4(x, j); \
      codes[j] = nf_e4m3s(__fmul_rn(v.x, inv)) | (nf_e4m3s(__fmul_rn(v.y, inv)) << 8) | (nf_e4m3s(__fmul_rn(v.z, inv)) << 16) | \
                 (nf_e4m3s(__fmul_rn(v.w, inv)) << 24); \
    } \
  }
NF_QUANT_F8(nf_quant_f8_f32, float)
NF_QUANT_F8(nf_quant_f8_bf16, __nv_bfloat16)

// v as the nearest E2M1 code, ties to the even code, saturating at 6.
__device__ __forceinline__ unsigned nf_e2m1(float v) {
  float a = fabsf(v);
  unsigned c = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
  return c | ((__float_as_uint(v) >> 28) & 8u);
}
__device__ __forceinline__ unsigned nf_e2m1x4(float4 v, float inv) {
  return nf_e2m1(__fmul_rn(v.x, inv)) | (nf_e2m1(__fmul_rn(v.y, inv)) << 4) | (nf_e2m1(__fmul_rn(v.z, inv)) << 8) |
         (nf_e2m1(__fmul_rn(v.w, inv)) << 12);
}

// NVFP4 codes and scales of n values (a multiple of 16) given *global: each
// 16 values take the scale E4M3(max |x| / (6 global)), the even value in the
// low nibble. 256 threads, 4 groups of 16 each.
#define NF_QUANT_FP4(name, T) \
  extern "C" __global__ void __launch_bounds__(256) name(const T *x, const float *global, uint2 *codes, unsigned char *scales, \
                                                         long long n) { \
    const float g = *global, ginv = __frcp_rn(g); \
    const long long n16 = n / 16, base = (long long)blockIdx.x * 256 * 4; \
    for (int i = 0; i < 4; i++) { \
      long long j = base + i * 256 + threadIdx.x; \
      if (j >= n16) return; \
      float4 a = nf_ld4(x, 4 * j), b = nf_ld4(x, 4 * j + 1), c = nf_ld4(x, 4 * j + 2), d = nf_ld4(x, 4 * j + 3); \
      float m = nf_max4(nf_max4(nf_max4(nf_max4(0.f, a), b), c), d); \
      unsigned s = nf_e4m3(__fmul_rn(__fmul_rn(m, 0.16666667f), ginv)); \
      scales[j] = (unsigned char)s; \
      if (s == 0u) { \
        codes[j] = make_uint2(0u, 0u); \
        continue; \
      } \
      const float inv = __frcp_rn(__fmul_rn(nf_e4m3_value(s), g)); \
      codes[j] = make_uint2(nf_e2m1x4(a, inv) | (nf_e2m1x4(b, inv) << 16), nf_e2m1x4(c, inv) | (nf_e2m1x4(d, inv) << 16)); \
    } \
  }
NF_QUANT_FP4(nf_quant_fp4_f32, float)
NF_QUANT_FP4(nf_quant_fp4_bf16, __nv_bfloat16)

// The value of a 4-bit code times s.
__device__ __forceinline__ float nf_fp4_value(unsigned c, float s) {
  const unsigned m = c & 7u; // 0, .5, 1, 1.5, 2, 3, 4, 6
  const float v = m < 4u ? (float)m * 0.5f : __uint_as_float((0x40000000u) + ((m - 4u) << 22));
  return __fmul_rn((c & 8u) ? -v : v, s);
}
__device__ __forceinline__ void nf_st(float *y, long long i, float v) { y[i] = v; }
__device__ __forceinline__ void nf_st(__nv_bfloat16 *y, long long i, float v) { y[i] = __float2bfloat16_rn(v); }

// y = e2m1 * (scale * global), n values; 256 threads, 16 values each.
#define NF_DEQUANT_FP4(name, T) \
  extern "C" __global__ void __launch_bounds__(256) name(const uint2 *codes, const unsigned char *scales, float global, T *y, \
                                                         long long n) { \
    const long long j = (long long)blockIdx.x * 256 + threadIdx.x; \
    if (j >= n / 16) return; \
    const uint2 c = codes[j]; \
    const float s = __fmul_rn(nf_e4m3_value(scales[j]), global); \
    for (int i = 0; i < 8; i++) { \
      nf_st(y, 16 * j + i, nf_fp4_value((c.x >> (4 * i)) & 15u, s)); \
      nf_st(y, 16 * j + 8 + i, nf_fp4_value((c.y >> (4 * i)) & 15u, s)); \
    } \
  }
NF_DEQUANT_FP4(nf_dequant_fp4_f32, float)
NF_DEQUANT_FP4(nf_dequant_fp4_bf16, __nv_bfloat16)

// Block scales from row order, in (rows, blocks), to the order cuBLASLt reads
// them in (VEC16_UE4M3; its header does not say, a probe with one bit of the
// index a GEMM did): tiles of 128 rows by 4 blocks, 512 bytes each, along the
// rows first, and in a tile row r at 16 (r % 32) + 4 (r / 32). out holds whole
// tiles. A thread moves the up to 4 blocks of one row of a tile.
extern "C" __global__ void nf_swizzle(const unsigned char *in, unsigned char *out, int rows, int blocks) {
  const int tiles = (blocks + 3) / 4;
  const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= (long long)rows * tiles) return;
  const int row = (int)(j / tiles), tile = (int)(j % tiles), r = row % 128;
  const long long to = ((long long)(row / 128) * tiles + tile) * 512 + (r % 32) * 16 + (r / 32) * 4;
  const long long from = (long long)row * blocks + tile * 4;
  for (int i = 0; i < 4 && tile * 4 + i < blocks; i++) out[to + i] = in[from + i];
}

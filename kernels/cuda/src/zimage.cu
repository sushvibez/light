// Fused kernels for the Z-Image DiT block on CUDA with BF16 GEMMs
// (models/zimage_fused.go): the F32 passes between the GEMMs, each written
// to give the bits of the unfused ops it replaces (RMSNorm, the interleaved
// RoPE's negation, products and sum, the residual add and the casts to
// BF16, as their own kernels compute them; __fmul_rn / __fadd_rn keep a
// product from being contracted into a following add, as the separate
// kernels never contract it).
//
// zimage_qk_bf16    q or k: RMSNorm per head (the rmsnorm_warp_f32
//                   reduction), interleaved-pair RoPE, BF16 out for the
//                   flash attention.
// zimage_rms_bf16   RMSNorm over a wide row (the rmsnorm_f32 reduction),
//                   BF16 out for the next GEMM.
// zimage_rms_res    x + RMSNorm(a) * w over wide rows (rmsnorm_f32, then
//                   add_f32), F32 out: a normed residual branch.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

// One warp per head row of y (rows of cols F32, cols a multiple of 32 up to
// 256; row i is token i / H). w (cols) the norm weight; cos / sin (S, cols)
// the token's tables, each pair's value twice. rot(z)[2i] = -z[2i+1],
// rot(z)[2i+1] = z[2i]; out = z * cos + rot(z) * sin, as applyFluxRoPE's
// neg, mul, mul and add kernels compute it. Eight rows per 256-thread block.
extern "C" __global__ void zimage_qk_bf16(const float *y, const float *w, const float *cos, const float *sin,
                                          __nv_bfloat16 *out, unsigned long rows, unsigned long cols, int H,
                                          float eps) {
  unsigned long row = (unsigned long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return; // whole warps leave together: the shuffles below stay inside one warp
  int lane = threadIdx.x & 31;
  const float *rowY = y + row * cols;
  float xv[8];
  float s = 0.0f;
  for (unsigned long j = lane, k = 0; j < cols; j += 32, k++) {
    float v = rowY[j];
    xv[k] = v;
    s += v * v;
  }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  float rms = rsqrtf(s / (float)cols + eps);
  const unsigned long t = (row / H) * cols;
  __nv_bfloat16 *rowO = out + row * cols;
  for (unsigned long j = lane, k = 0; j < cols; j += 32, k++) {
    float z = xv[k] * rms * w[j];                  // rmsnorm_warp_f32
    float p = __shfl_xor_sync(0xffffffffu, z, 1); // the pair's other half (lane ^ 1 holds j ^ 1)
    float r = (j & 1) ? p : -p;                    // neg_f32, concat
    float o = __fadd_rn(__fmul_rn(z, cos[t + j]), __fmul_rn(r, sin[t + j]));
    rowO[j] = __float2bfloat16(o);
  }
}

// The widest row ops.RMSNorm reduces with rmsnorm_warp_f32
// (kernels/cuda/norm.go rmsnormWarpMaxCols).
#define ZIMAGE_WARP_MAX_COLS 512

// 1 / rms of one row as ops.RMSNorm's kernel for its width computes it: the
// rmsnorm_warp_f32 warp reduction up to ZIMAGE_WARP_MAX_COLS, else the
// rmsnorm_f32 block reduction (256 threads): the same order of additions.
// sdata holds at least 8 floats.
__device__ __forceinline__ float zimage_row_rms(const float *rowX, unsigned long cols, float eps, float *sdata) {
  int tid = threadIdx.x;
  int bs = blockDim.x;
  if (cols <= ZIMAGE_WARP_MAX_COLS) {
    if (tid < 32) {
      float s = 0.0f;
      for (unsigned long j = tid; j < cols; j += 32) {
        float v = rowX[j];
        s += v * v;
      }
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (tid == 0) sdata[0] = s;
    }
    __syncthreads();
    return rsqrtf(sdata[0] / (float)cols + eps);
  }
  float thread_sum = 0.0f;
  for (unsigned long j = tid; j < cols; j += bs) {
    float v = rowX[j];
    thread_sum += v * v;
  }
  for (int o = 16; o > 0; o >>= 1) thread_sum += __shfl_xor_sync(0xffffffffu, thread_sum, o);
  if ((tid & 31) == 0) sdata[tid >> 5] = thread_sum;
  __syncthreads();
  if (tid < 32) {
    float v = tid < (bs >> 5) ? sdata[tid] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (tid == 0) sdata[0] = v;
  }
  __syncthreads();
  return rsqrtf(sdata[0] / (float)cols + eps);
}

// out = bf16(x * rms * w), one 256-thread block per row.
extern "C" __global__ void zimage_rms_bf16(const float *x, const float *w, __nv_bfloat16 *out, unsigned long rows,
                                           unsigned long cols, float eps) {
  __shared__ float sdata[32];
  unsigned long row = blockIdx.x;
  if (row >= rows) return;
  const float *rowX = x + row * cols;
  float rms = zimage_row_rms(rowX, cols, eps, sdata);
  __nv_bfloat16 *rowOut = out + row * cols;
  for (unsigned long j = threadIdx.x; j < cols; j += blockDim.x) rowOut[j] = __float2bfloat16(rowX[j] * rms * w[j]);
}

// out = x + a * rms(a) * w, one 256-thread block per row (out may be x).
extern "C" __global__ void zimage_rms_res(const float *x, const float *a, const float *w, float *out,
                                          unsigned long rows, unsigned long cols, float eps) {
  __shared__ float sdata[32];
  unsigned long row = blockIdx.x;
  if (row >= rows) return;
  const float *rowA = a + row * cols;
  float rms = zimage_row_rms(rowA, cols, eps, sdata);
  const float *rowX = x + row * cols;
  float *rowOut = out + row * cols;
  for (unsigned long j = threadIdx.x; j < cols; j += blockDim.x)
    rowOut[j] = __fadd_rn(rowX[j], __fmul_rn(rowA[j] * rms, w[j]));
}

// Decode-step linears at F32: one activation row against up to four
// nn.Linear weights ((N, K) row-major F32, no bias) in a single launch, with
// the passes around them folded in (ops.RowLinearF32): the residual before,
// its LayerNorm, the erf-GELU after. A cuBLAS GEMM on one row takes ~35 us
// for a 1024 x 1024 weight on a card that reads it in 3.

#include <cuda_runtime.h>

#define ROW_MAX_SEG 4
#define ROW_WARPS 8

struct RowSeg {
  const float *w;
  float *y;
  int n;
  int pad;
};
struct RowSegs {
  RowSeg s[ROW_MAX_SEG];
};

// Sum of v over the block's 256 threads; sh holds ROW_WARPS floats.
__device__ __forceinline__ float row_sum(float v, float *sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int lane = threadIdx.x & 31;
  if (lane == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  v = lane < ROW_WARPS ? sh[lane] : 0.f;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  return v;
}

// Grid ceil(sum N_i / 8), 256 threads, shared K + ROW_WARPS floats, K a
// multiple of 4. h = x + r (r optional; written to xout by block 0), then
// its LayerNorm when gamma is set. Row j of the concatenated outputs is
// h . w_j, through erf-GELU with gelu set, in segment i at j - sum_{l<i} N_l.
// xout and the outputs must not alias x or r: the blocks all read those.
extern "C" __global__ void row_gemv_f32(const float *x, const float *r, float *xout, const float *gamma, const float *beta,
                                        RowSegs segs, int nseg, int K, float eps, int gelu) {
  extern __shared__ float xs[];
  float *sh = xs + K;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float s = 0.f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    float v = x[i];
    if (r) {
      v += r[i];
      if (blockIdx.x == 0) xout[i] = v;
    }
    xs[i] = v;
    s += v;
  }
  if (gamma) {
    const float mean = row_sum(s, sh) / (float)K;
    float q = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
      const float d = xs[i] - mean;
      q += d * d;
    }
    const float inv = rsqrtf(row_sum(q, sh) / (float)K + eps);
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = (xs[i] - mean) * inv * gamma[i] + beta[i];
  }
  __syncthreads();
  int row = blockIdx.x * ROW_WARPS + warp, seg = 0;
  while (seg < nseg && row >= segs.s[seg].n) {
    row -= segs.s[seg].n;
    seg++;
  }
  if (seg >= nseg) return;
  const float *w = segs.s[seg].w + (long long)row * K;
  float acc = 0.f;
#pragma unroll 4
  for (int c = lane * 4; c < K; c += 128) {
    const float4 a = __ldg(reinterpret_cast<const float4 *>(w + c));
    const float4 b = *reinterpret_cast<const float4 *>(xs + c);
    acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) {
    if (gelu) acc = 0.5f * acc * (1.f + erff(acc * 0.70710678118654752f));
    segs.s[seg].y[row] = acc;
  }
}

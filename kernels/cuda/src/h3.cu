// Fused kernels for MiniMax-H3's DiT blocks (models/minimax_h3_fused.go):
// the F32 passes over the (tokens, D) activations between the BF16 GEMMs,
// whose inputs they write in BF16.
//
// h3_res_rms  the gated residual x += y * gate (y optional), then RMSNorm
//             of x and the AdaLN modulation * (1 + scale) + shift (out
//             optional). Every token names its own modulation row.
// h3_qk       q or k from its projection: RMSNorm per head, then rotate-half
//             RoPE on the first R channels of the head.
//
// Arithmetic follows the unfused ops (F32, round-to-nearest casts).

#include <cuda_runtime.h>
#include <cuda_bf16.h>

__device__ __forceinline__ void h3_st4(float *p, float4 v) { *reinterpret_cast<float4 *>(p) = v; }
__device__ __forceinline__ void h3_st4(__nv_bfloat16 *p, float4 v) {
  __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
  *reinterpret_cast<uint2 *>(p) =
      make_uint2(*reinterpret_cast<unsigned *>(&a), *reinterpret_cast<unsigned *>(&b));
}

#define H3_SLOTS 6 // float4 slots per thread: cols <= 6 * 4 * 256 = 6144

// One block (256 threads) per row of x (rows, cols) F32, cols a multiple of
// 4 up to 6144. With y: x += y * gate[gidx[row]] in place. With out: out =
// x * rsqrt(mean(x^2) + eps) * w * (1 + scale[nidx[row]]) + shift[nidx[row]].
// gate rows are gstride apart, scale and shift rows nstride.
template <typename T>
__device__ __forceinline__ void h3_res_rms(float *x, const float *y, const float *gate, const long *gidx, long gstride,
                                           const float *w, const float *scale, const float *shift, const long *nidx,
                                           long nstride, T *out, long rows, int cols, float eps) {
  __shared__ float sh[32];
  long row = blockIdx.x;
  if (row >= rows) return;
  const int n4 = cols / 4;
  float *xr = x + row * cols;
  const float *yr = y ? y + row * cols : nullptr, *g = y ? gate + gidx[row] * gstride : nullptr;
  float4 v[H3_SLOTS];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < H3_SLOTS; i++) {
    int j = threadIdx.x + i * blockDim.x;
    if (j < n4) {
      v[i] = *reinterpret_cast<const float4 *>(xr + 4 * j);
      if (yr) {
        float4 u = *reinterpret_cast<const float4 *>(yr + 4 * j), t = *reinterpret_cast<const float4 *>(g + 4 * j);
        v[i].x += u.x * t.x;
        v[i].y += u.y * t.y;
        v[i].z += u.z * t.z;
        v[i].w += u.w * t.w;
        *reinterpret_cast<float4 *>(xr + 4 * j) = v[i];
      }
      s += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
  }
  if (!out) return;
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  if (lane == 0) sh[warp] = s;
  __syncthreads();
  s = lane < nw ? sh[lane] : 0.f;
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float inv = rsqrtf(s / (float)cols + eps);
  const float *sc = scale + nidx[row] * nstride, *sf = shift + nidx[row] * nstride;
#pragma unroll
  for (int i = 0; i < H3_SLOTS; i++) {
    int j = threadIdx.x + i * blockDim.x;
    if (j < n4) {
      float4 a = *reinterpret_cast<const float4 *>(w + 4 * j), b = *reinterpret_cast<const float4 *>(sc + 4 * j),
             c = *reinterpret_cast<const float4 *>(sf + 4 * j);
      h3_st4(out + row * cols + 4 * j,
             make_float4(v[i].x * inv * a.x * (b.x + 1.f) + c.x, v[i].y * inv * a.y * (b.y + 1.f) + c.y,
                         v[i].z * inv * a.z * (b.z + 1.f) + c.z, v[i].w * inv * a.w * (b.w + 1.f) + c.w));
    }
  }
}

#define H3_RES_RMS(name, T) \
  extern "C" __global__ void __launch_bounds__(256) name(float *x, const float *y, const float *gate, const long *gidx, \
  long gstride, const float *w, const float *scale, const float *shift, const long *nidx, long nstride, T *out, \
  long rows, int cols, float eps) { \
    h3_res_rms<T>(x, y, gate, gidx, gstride, w, scale, shift, nidx, nstride, out, rows, cols, eps); \
  }
H3_RES_RMS(h3_res_rms_f32, float)
H3_RES_RMS(h3_res_rms_bf16, __nv_bfloat16)

// A warp per head row: y (n, 128) F32 holds S tokens of H heads (row i is
// token i / H). z = y * rsqrt(mean(y^2) + eps) * w; the first R channels (R a
// multiple of 8) turn rotate-half style with the token's tables cos / sin
// (S, R): z[c] cos[c] - z[c + R/2] sin[c] below R/2, z[c] cos[c] + z[c - R/2]
// sin[c] above.
extern "C" __global__ void h3_qk_bf16(const float *y, const float *w, const float *cos, const float *sin,
                                      __nv_bfloat16 *out, long n, int H, int R, float eps) {
  const long i = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (i >= n) return;
  const int lane = threadIdx.x & 31, half = R / 8; // lanes between partners
  float4 v = *reinterpret_cast<const float4 *>(y + i * 128 + 4 * lane);
  float s = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float inv = rsqrtf(s / 128.f + eps);
  const float4 g = *reinterpret_cast<const float4 *>(w + 4 * lane);
  v.x *= inv * g.x;
  v.y *= inv * g.y;
  v.z *= inv * g.z;
  v.w *= inv * g.w;
  // Every lane takes part in the shuffles; lanes past R ignore the result.
  const int from = lane < half ? lane + half : (lane < 2 * half ? lane - half : lane);
  float4 p;
  p.x = __shfl_sync(0xffffffffu, v.x, from);
  p.y = __shfl_sync(0xffffffffu, v.y, from);
  p.z = __shfl_sync(0xffffffffu, v.z, from);
  p.w = __shfl_sync(0xffffffffu, v.w, from);
  if (lane < 2 * half) {
    const long t = i / H * R + 4 * lane;
    const float4 c = *reinterpret_cast<const float4 *>(cos + t), d = *reinterpret_cast<const float4 *>(sin + t);
    const float q = lane < half ? -1.f : 1.f;
    v.x = v.x * c.x + q * p.x * d.x;
    v.y = v.y * c.y + q * p.y * d.y;
    v.z = v.z * c.z + q * p.z * d.z;
    v.w = v.w * c.w + q * p.w * d.w;
  }
  h3_st4(out + i * 128 + 4 * lane, v);
}

// Qwen4's hyper-connections (ops/qwen4_hc.go): the elementwise work around
// the three projections of a gated residual, in four launches where the
// separate ops took about twenty a mixer (most of a decode step's launches).
// Activations are T (F32 or BF16); every value is rounded to T where the
// separate ops round it, so the results are theirs.
//
//   hc_norm_*    each stream's RMSNorm times its weight, F32, and its copy at T
//   hc_gate_*    silu(x · scale), the low-rank gate's activation
//   hc_mix_*     the mean of the streams gated by sigmoid(up), and each
//                stream's injection weight 2 · sigmoid(inject · scale)
//   hc_inject_*  every stream plus the block's output times its weight

#include <cuda_runtime.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float hc_f(float v) { return v; }
__device__ __forceinline__ float hc_f(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T> __device__ __forceinline__ T hc_to(float v);
template <> __device__ __forceinline__ float hc_to<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 hc_to<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
// v rounded to T and back.
template <typename T> __device__ __forceinline__ float hc_round(float v) { return hc_f(hc_to<T>(v)); }

// One block per (row, stream) of x (rows, S·D): n = x · rsqrt(mean(x²) + eps)
// · w[stream] in F32 (as RMSNorm with unit weight, then the product), flat =
// n at T.
template <typename T>
__device__ void hc_norm_t(const T *x, const float *w, float *n, T *flat, int S, int D, float eps) {
  __shared__ float part[32];
  const long long row = blockIdx.x;
  const float *ws = w + (row % S) * D;
  x += row * D;
  n += row * D;
  flat += row * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = hc_f(x[i]);
    ss += v * v;
  }
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) part[0] = v;
  }
  __syncthreads();
  const float r = rsqrtf(part[0] / (float)D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = hc_f(x[i]) * r * 1.0f * ws[i];
    n[i] = v;
    flat[i] = hc_to<T>(v);
  }
}

// y = silu(x · scale), with x · scale rounded to T first (an affine, then a
// SiLU).
template <typename T> __device__ void hc_gate_t(const T *x, T *y, long long count, float scale) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float v = hc_round<T>(hc_f(x[i]) * scale);
  y[i] = hc_to<T>(v / (1.0f + expf(-v)));
}

// ceil(D / blockDim) blocks a row. out[row, d] = mean over the streams s of
// sigmoid(up[row, s, d]) (rounded to T) · n[row, s, d], at T. With inj, the
// first block of a row also writes w[row, s] = 2 · sigmoid(inj[row, s] ·
// scale), each step rounded to T.
template <typename T>
__device__ void hc_mix_t(const T *up, const float *n, const T *inj, T *out, T *w, int S, int D, float scale) {
  const int per = (D + blockDim.x - 1) / blockDim.x;
  const long long row = blockIdx.x / per;
  const int part = blockIdx.x % per, d = part * blockDim.x + threadIdx.x;
  if (d < D) {
    float acc = 0.f;
    for (int s = 0; s < S; s++) {
      const long long at = (row * S + s) * D + d;
      const float u = hc_f(up[at]);
      acc += hc_round<T>(1.0f / (1.0f + expf(-u))) * n[at];
    }
    out[row * D + d] = hc_to<T>(acc * scale);
  }
  if (inj != nullptr && part == 0 && threadIdx.x < S) {
    const float v = hc_round<T>(hc_f(inj[row * S + threadIdx.x]) * scale);
    const float g = hc_round<T>(1.0f / (1.0f + expf(-v)));
    w[row * S + threadIdx.x] = hc_to<T>(2.0f * g);
  }
}

// out[row, s, d] = h[row, s, d] + x[row, d] · w[row, s], the product rounded
// to T first.
template <typename T> __device__ void hc_inject_t(const T *h, const T *x, const T *w, T *out, int S, int D, long long count) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const long long row = i / ((long long)S * D);
  const int s = (int)(i / D % S), d = (int)(i % D);
  const float p = hc_round<T>(hc_f(x[row * D + d]) * hc_f(w[row * S + s]));
  out[i] = hc_to<T>(hc_f(h[i]) + p);
}

#define HC_KERNELS(sfx, T)                                                                                             \
  extern "C" __global__ void hc_norm_##sfx(const T *x, const float *w, float *n, T *flat, int S, int D, float eps) {  \
    hc_norm_t<T>(x, w, n, flat, S, D, eps);                                                                          \
  }                                                                                                                    \
  extern "C" __global__ void hc_gate_##sfx(const T *x, T *y, long long count, float scale) {                         \
    hc_gate_t<T>(x, y, count, scale);                                                                                \
  }                                                                                                                    \
  extern "C" __global__ void hc_mix_##sfx(const T *up, const float *n, const T *inj, T *out, T *w, int S, int D,      \
                                          float scale) {                                                               \
    hc_mix_t<T>(up, n, inj, out, w, S, D, scale);                                                                    \
  }                                                                                                                    \
  extern "C" __global__ void hc_inject_##sfx(const T *h, const T *x, const T *w, T *out, int S, int D,                \
                                             long long count) {                                                        \
    hc_inject_t<T>(h, x, w, out, S, D, count);                                                                       \
  }

HC_KERNELS(f32, float)
HC_KERNELS(bf16, __nv_bfloat16)

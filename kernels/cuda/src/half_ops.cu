// F16 versions of the ops a half-precision diffusion VAE and UNet need
// beyond the plain elementwise ones (elementwise.cu): softmax, GroupNorm, the
// zero pad, and the parametrised / extra unary ops BF16 has in bf16_ops.cu.
// Storage is F16; every kernel computes in F32.
//
// Built with scripts/nvrtc_ptx.py. Only fixed-width integer types in kernel
// parameters.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

static __device__ __forceinline__ float h2f(__half x) { return __half2float(x); }
static __device__ __forceinline__ __half f2h(float x) { return __float2half(x); }

// Block-wide sum / max of v over blockDim.x (a multiple of 32, <= 1024);
// part holds 32 floats. Every thread gets the result.
static __device__ __forceinline__ float block_sum(float v, float *part) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads(); // part may still be read by an earlier call
  if ((threadIdx.x & 31) == 0) part[w] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < nw; i++) s += part[i];
  return s;
}
static __device__ __forceinline__ float block_max(float v, float *part) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) part[w] = v;
  __syncthreads();
  float m = -INFINITY;
  for (int i = 0; i < nw; i++) m = fmaxf(m, part[i]);
  return m;
}

// softmax_f16: last-axis softmax, one block per row. Unlike softmax_bf16 the
// exponentials are recomputed from the input for the output rather than
// stored and re-read at 16 bits, so each output is rounded once.
extern "C" __global__ void softmax_f16(const __half *a, __half *out, unsigned long long rows,
                                      unsigned long long cols) {
  __shared__ float part[32];
  const unsigned long long row = blockIdx.x;
  if (row >= rows) return;
  const __half *ra = a + row * cols;
  __half *ro = out + row * cols;
  float m = -INFINITY;
  for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) m = fmaxf(m, h2f(ra[j]));
  m = block_max(m, part);
  float s = 0.f;
  for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) s += expf(h2f(ra[j]) - m);
  const float inv = 1.f / block_sum(s, part);
  for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) ro[j] = f2h(expf(h2f(ra[j]) - m) * inv);
}

// groupnorm_f16: (N, C, HW) F16 with F16 gamma / beta (C,); one block per
// (n, group). Mean first, then the variance as the mean of (x - mean)^2, so
// a large mean does not cancel the variance.
extern "C" __global__ void groupnorm_f16(const __half *x, const __half *gamma, const __half *beta, __half *out,
                                        unsigned long long N, unsigned long long C, unsigned long long G,
                                        unsigned long long HW, float eps) {
  __shared__ float part[32];
  const unsigned long long ng = blockIdx.x, n = ng / G, g = ng % G;
  const unsigned long long Cg = C / G, M = Cg * HW;
  const __half *xp = x + (n * C + g * Cg) * HW;
  __half *op = out + (n * C + g * Cg) * HW;
  float s = 0.f;
  for (unsigned long long i = threadIdx.x; i < M; i += blockDim.x) s += h2f(xp[i]);
  const float mean = block_sum(s, part) / (float)M;
  float q = 0.f;
  for (unsigned long long i = threadIdx.x; i < M; i += blockDim.x) {
    const float d = h2f(xp[i]) - mean;
    q += d * d;
  }
  const float inv = rsqrtf(block_sum(q, part) / (float)M + eps);
  for (unsigned long long i = threadIdx.x; i < M; i += blockDim.x) {
    const unsigned long long c = g * Cg + i / HW;
    op[i] = f2h((h2f(xp[i]) - mean) * inv * h2f(gamma[c]) + h2f(beta[c]));
  }
}

// pad_u16: zero pad of any 16-bit dtype (F16 or BF16: zero bits are +0) along
// one axis, the same contract as pad_f32 in shape_ops.cu.
extern "C" __global__ void pad_u16(const unsigned short *in, unsigned short *out, unsigned long long outer,
                                  unsigned long long size, unsigned long long outSize, unsigned long long inner,
                                  long long left) {
  const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= outer * outSize * inner) return;
  const unsigned long long i = idx % inner, rest = idx / inner;
  const long long d = (long long)(rest % outSize);
  const unsigned long long o = rest / outSize;
  const long long src = d - left;
  out[idx] = (src < 0 || src >= (long long)size) ? (unsigned short)0 : in[(o * size + (unsigned long long)src) * inner + i];
}

#define UN_F16(NAME, EXPR)                                                                     \
  extern "C" __global__ void NAME(const __half *a, __half *out, unsigned long long n) {        \
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;    \
    if (i < n) {                                                                               \
      const float av = h2f(a[i]);                                                              \
      out[i] = f2h(EXPR);                                                                      \
    }                                                                                          \
  }
#define UN_F16_P(NAME, EXPR)                                                                              \
  extern "C" __global__ void NAME(const __half *a, __half *out, unsigned long long n, float p0, float p1) { \
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;               \
    if (i < n) {                                                                                          \
      const float av = h2f(a[i]);                                                                         \
      out[i] = f2h(EXPR);                                                                                 \
    }                                                                                                     \
  }

UN_F16(sign_f16, av > 0.0f ? 1.0f : (av < 0.0f ? -1.0f : 0.0f))
UN_F16(erf_f16, erff(av))
UN_F16(recip_f16, 1.0f / av)
UN_F16(sqr_f16, av *av)
UN_F16(mish_f16, av *tanhf(av > 20.0f ? av : log1pf(expf(av))))
UN_F16(hard_sigmoid_f16, fminf(fmaxf((av + 3.0f) / 6.0f, 0.0f), 1.0f))
UN_F16(hard_swish_f16, av *fminf(fmaxf((av + 3.0f) / 6.0f, 0.0f), 1.0f))
UN_F16(abs_f16, fabsf(av))
UN_F16(sin_f16, sinf(av))
UN_F16(cos_f16, cosf(av))

UN_F16_P(clamp_f16, fminf(fmaxf(av, p0), p1))
UN_F16_P(elu_f16, av > 0.0f ? av : p0 *(expf(av) - 1.0f))
UN_F16_P(leaky_relu_f16, av > 0.0f ? av : p0 *av)
UN_F16_P(powf_f16, powf(av, p0))
UN_F16_P(affine_f16, av *p0 + p1)

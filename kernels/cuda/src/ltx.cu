// Fused kernels for LTX-2's DiT blocks (models/ltx2_fused.go): the F32
// passes between the BF16 GEMMs that write the next GEMM's or the flash
// attention's BF16 input. The gated residual, RMSNorm and modulation reuse
// h3_res_rms (src/h3.cu).
//
// ltx_qk_bf16    q or k from its projection: RMSNorm over the whole row (all
//                heads) times w, then LTX's split RoPE per head with tables
//                (S, H, Dh/2) (optional).
// ltx_gate_bf16  the attention output times the per-head gate 2 * sigmoid(l).
// gelu_f32_bf16  tanh-approximation GELU, rounded to BF16.
//
// Arithmetic follows the unfused ops (F32, round-to-nearest casts).

#include <cuda_runtime.h>
#include <cuda_bf16.h>

// One block (256 threads) per token row of y (rows, cols) F32, cols = H * Dh
// (Dh even). z = y * rsqrt(mean(y^2) + eps) * w. Without tables, out = z;
// with them (S rows, row t takes table row t % S), per head the halves
// (a, b) of z become (a cos - b sin, b cos + a sin), cos / sin (S, H, Dh/2).
extern "C" __global__ void __launch_bounds__(256) ltx_qk_bf16(const float *y, const float *w, const float *cos,
                                                              const float *sin, __nv_bfloat16 *out, long rows,
                                                              int cols, int H, int Dh, long S, float eps) {
  __shared__ float sh[32];
  const long row = blockIdx.x;
  if (row >= rows) return;
  const float *yr = y + row * cols;
  float s = 0.f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const float v = yr[j];
    s += v * v;
  }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  if (lane == 0) sh[warp] = s;
  __syncthreads();
  s = lane < nw ? sh[lane] : 0.f;
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float inv = rsqrtf(s / (float)cols + eps);
  __nv_bfloat16 *o = out + row * cols;
  if (S <= 0) {
    for (int j = threadIdx.x; j < cols; j += blockDim.x) o[j] = __float2bfloat16_rn(yr[j] * inv * w[j]);
    return;
  }
  const int half = Dh / 2;
  const long tbase = (row % S) * (long)H * half;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const int h = j / Dh, c = j - h * Dh;
    const float z = yr[j] * inv * w[j];
    float r;
    if (c < half) {
      const int p = j + half;
      const float b = yr[p] * inv * w[p];
      const long t = tbase + (long)h * half + c;
      r = z * cos[t] - b * sin[t];
    } else {
      const int p = j - half;
      const float a = yr[p] * inv * w[p];
      const long t = tbase + (long)h * half + (c - half);
      r = z * cos[t] + a * sin[t];
    }
    o[j] = __float2bfloat16_rn(r);
  }
}

// o (n = rows * H * Dh) F32, l (rows * H) F32 gate logits: out = o * 2 * sigmoid(l).
extern "C" __global__ void ltx_gate_bf16(const float *o, const float *l, __nv_bfloat16 *out, long n, int Dh) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = 2.f * (1.f / (1.f + expf(-l[i / Dh])));
  out[i] = __float2bfloat16_rn(o[i] * g);
}

// Tanh-approximation GELU of x (n) F32, rounded to BF16 (gelu_f32's formula).
extern "C" __global__ void gelu_f32_bf16(const float *x, __nv_bfloat16 *out, long n) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float av = x[i];
  out[i] = __float2bfloat16_rn(0.5f * av * (1.0f + tanhf(0.7978845608028654f * (av + 0.044715f * av * av * av))));
}

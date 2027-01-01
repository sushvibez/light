// Fused kernels for MiniMax-H3's ViT video decoder (models/minimax_h3_vae.go):
// the F32 passes between its BF16 GEMMs, each written to give the bits of
// the unfused ops it replaces (the bias add, RMSNorm, RoPE, SiLU, products
// and casts as their own kernels compute them; __fmul_rn keeps a product
// from being contracted into a following add, as the separate kernels never
// contract it).
//
// h3vae_qk_bf16       q or k: bias add, RMSNorm per 64-wide head (the
//                     rmsnorm_warp_f32 reduction), rotate-half RoPE on the
//                     first R channels, BF16 out for the flash attention.
// h3vae_bias_bf16     v: bias add, BF16 out.
// h3vae_swiglu_bf16   (u + bu) * silu(g + bg), BF16 out for the down GEMM.
// h3vae_res_f32       x + (y + b) * s: a scaled residual branch with its bias.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

// One warp per head row of y (n rows of cols = 64 F32; row i is token i / H,
// head i % H). bias (H * cols) and w (cols) as the unfused ops read them;
// cos / sin (S, R) the token's tables. Eight rows per 256-thread block.
extern "C" __global__ void h3vae_qk_bf16(const float *y, const float *bias, const float *w, const float *cos,
                                         const float *sin, __nv_bfloat16 *out, unsigned long rows, unsigned long cols,
                                         int H, int R, float eps) {
  __shared__ float zs[8][64];
  unsigned long row = (unsigned long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return; // whole warps leave together: no barrier below spans warps
  int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
  const float *rowY = y + row * cols, *rowB = bias + (row % H) * cols;
  float xv[2];
  float s = 0.0f;
  for (unsigned long j = lane, k = 0; j < cols; j += 32, k++) {
    float v = rowY[j] + rowB[j]; // add_strided_f32
    xv[k] = v;
    s += v * v;
  }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  float rms = rsqrtf(s / (float)cols + eps);
  for (unsigned long j = lane, k = 0; j < cols; j += 32, k++) zs[wi][j] = xv[k] * rms * w[j];
  __syncwarp();
  const long t = (long)(row / H) * R;
  const int half = R / 2;
  __nv_bfloat16 *rowO = out + row * cols;
  for (unsigned long j = lane; j < cols; j += 32) {
    float z = zs[wi][j];
    if ((int)j < R) {
      float p = (int)j < half ? -zs[wi][j + half] : zs[wi][j - half];
      z = __fmul_rn(z, cos[t + j]) + __fmul_rn(p, sin[t + j]);
    }
    rowO[j] = __float2bfloat16(z);
  }
}

// out[i] = bf16(y[i] + b[i % cols]).
extern "C" __global__ void h3vae_bias_bf16(const float *y, const float *b, __nv_bfloat16 *out, unsigned long n,
                                           unsigned long cols) {
  unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16(y[i] + b[i % cols]);
}

// out[i] = bf16((u[i] + bu[c]) * silu(g[i] + bg[c])), c = i % cols; silu as
// silu_f32 computes it.
extern "C" __global__ void h3vae_swiglu_bf16(const float *g, const float *bg, const float *u, const float *bu,
                                             __nv_bfloat16 *out, unsigned long n, unsigned long cols) {
  unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned long c = i % cols;
  float av = g[i] + bg[c];
  float sv = av / (1.0f + expf(-av));
  float uv = u[i] + bu[c];
  out[i] = __float2bfloat16(uv * sv); // mul_f32, then the cast: nothing to contract
}

// out[i] = x[i] + (y[i] + b[c]) * s[c], c = i % cols.
extern "C" __global__ void h3vae_res_f32(const float *x, const float *y, const float *b, const float *s, float *out,
                                         unsigned long n, unsigned long cols) {
  unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned long c = i % cols;
  float v = y[i] + b[c];
  out[i] = x[i] + __fmul_rn(v, s[c]);
}

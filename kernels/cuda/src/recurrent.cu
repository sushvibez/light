// Recurrent sequence mixers of the small language models: Mamba-1's
// selective scan (ops.Mamba.Scan) and RWKV v5 / v6's WKV (ops.WKV). F32
// arithmetic; CUDA counterparts of kernels/cpu/mamba.go and rwkv.go, which
// give the math and shapes.
//
// Both walk the sequence in order inside one launch, so a prompt of any
// length is one kernel, the state carries between calls (a decode step reads
// st and writes fin, which may be the same buffer: every thread reads and
// writes only its own state entries) and the result does not depend on
// where the sequence is cut.
//
// Built with scripts/nvrtc_ptx.py. Only fixed-width integer types in kernel
// parameters.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float rec_load(const void *p, long long i, int bf16) {
  return bf16 ? __bfloat162float(((const __nv_bfloat16 *)p)[i]) : ((const float *)p)[i];
}

// mamba_scan_f32: per batch row b and channel e, with the state h (N):
//   d_t = softplus(dt_t + dt_bias[e])
//   h[n] <- exp(neg_a[e, n] d_t) h[n] + d_t x_t B_t[n]
//   y_t = (h . C_t + D[e] x_t) silu(z_t)
// x, dt (B, T, E) F32; xdbc (B, T, R + 2N) F32 rows [dt_low: R | B_t | C_t];
// proj (B, T, 2E) F32 or BF16, z its second half; coef (E, N + 2) rows
// [neg_a | dt_bias | D]; st, fin (B, E, N).
//
// A group of L lanes (L a power of two, the smallest >= N up to 32) owns one
// channel: lane l keeps h[l + k L] for k < MS_K in registers (N <= 32 MS_K),
// and the dot product with C_t is a shuffle reduction within the group.
// blockDim.x = 256 holds 256 / L channels.
#define MS_K 4

extern "C" __global__ void __launch_bounds__(256) mamba_scan_f32(
    const float *xs, const float *dts, const float *xdbc, const void *proj, const float *coef, const float *st,
    float *fin, float *out, int B, int T, int E, int N, int R, int L, int bf16) {
  const int tid = threadIdx.x, lane = tid & (L - 1);
  const long long be = (long long)blockIdx.x * (blockDim.x / L) + tid / L;
  if (be >= (long long)B * E) return; // a whole group leaves together
  const unsigned mask = L == 32 ? 0xffffffffu : ((1u << L) - 1u) << ((tid & 31) & ~(L - 1));
  const int b = (int)(be / E), e = (int)(be % E), W = R + 2 * N;
  const float *c = coef + (long long)e * (N + 2);
  const float bias = c[N], skip = c[N + 1];
  float h[MS_K], a[MS_K];
#pragma unroll
  for (int k = 0; k < MS_K; k++) {
    const int n = lane + k * L;
    h[k] = n < N ? st[be * N + n] : 0.f;
    a[k] = n < N ? c[n] : 0.f;
  }
  for (int t = 0; t < T; t++) {
    const long long bt = (long long)b * T + t;
    const float x = xs[bt * E + e];
    const float v = dts[bt * E + e] + bias;
    const float d = v > 20.f ? v : log1pf(expf(v));
    const float u = d * x;
    const float *row = xdbc + bt * W + R;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < MS_K; k++) {
      const int n = lane + k * L;
      if (n < N) {
        const float s = expf(a[k] * d) * h[k] + u * row[n];
        h[k] = s;
        acc += s * row[N + n];
      }
    }
    for (int o = L >> 1; o > 0; o >>= 1) acc += __shfl_xor_sync(mask, acc, o);
    if (lane == 0) {
      const float y = acc + skip * x;
      const float z = rec_load(proj, bt * 2 * E + E + e, bf16);
      out[bt * E + e] = y * z / (1.f + expf(-z));
    }
  }
#pragma unroll
  for (int k = 0; k < MS_K; k++) {
    const int n = lane + k * L;
    if (n < N) fin[be * N + n] = h[k];
  }
}

// rwkv_wkv_f32: per batch row b and head h, with the state s (N x N, row j
// a key channel, column i a value channel), for each token t:
//   y_t[i] = sum_j r_t[j] (u[j] k_t[j] v_t[i] + s[j, i])
//   s[j, i] <- exp(-exp(w_t[j])) s[j, i] + k_t[j] v_t[i]
// r, k, v (B, T, C) with C = H N; w (B, T, C), or (C,) when is_static (v5);
// u (C,); st, fin (B, H, N, N). BlinkDL's wkv5 / wkv6 forward.
//
// One block of ceil(N / 32) warps per (b, h); thread i keeps column i of s
// in registers (N <= WKV_MAX) and r, k and the decay of the current token
// are staged in shared memory.
#define WKV_MAX 64

// The decay exp(-exp(w)) in double: it sits near 1 for slow channels, where
// the state keeps hundreds of tokens and the fast-math exp's relative error
// would compound through them. It costs one exp per channel and token.
static __device__ __forceinline__ float wkv_decay(float w) { return (float)exp(-exp((double)w)); }

extern "C" __global__ void __launch_bounds__(WKV_MAX) rwkv_wkv_f32(
    const float *r, const float *k, const float *v, const float *w, const float *u, const float *st, float *fin,
    float *out, int B, int T, int H, int N, int is_static) {
  __shared__ float rs[WKV_MAX], ks[WKV_MAX], ds[WKV_MAX], us[WKV_MAX];
  const int bh = blockIdx.x, b = bh / H, h = bh % H, i = threadIdx.x, C = H * N;
  const bool live = i < N;
  const long long sbase = (long long)bh * N * N;
  float s[WKV_MAX];
#pragma unroll
  for (int j = 0; j < WKV_MAX; j++) s[j] = (live && j < N) ? st[sbase + (long long)j * N + i] : 0.f;
  if (live) {
    us[i] = u[h * N + i];
    if (is_static) ds[i] = wkv_decay(w[h * N + i]);
  }
  for (int t = 0; t < T; t++) {
    const long long base = ((long long)b * T + t) * C + h * N;
    __syncthreads(); // the previous token's stage is consumed
    if (live) {
      rs[i] = r[base + i];
      ks[i] = k[base + i];
      if (!is_static) ds[i] = wkv_decay(w[base + i]);
    }
    __syncthreads();
    if (live) {
      const float vi = v[base + i];
      float y = 0.f;
#pragma unroll
      for (int j = 0; j < WKV_MAX; j++) {
        if (j < N) {
          const float kv = ks[j] * vi;
          y += rs[j] * (us[j] * kv + s[j]);
          s[j] = s[j] * ds[j] + kv;
        }
      }
      out[base + i] = y;
    }
  }
  if (live) {
#pragma unroll
    for (int j = 0; j < WKV_MAX; j++)
      if (j < N) fin[sbase + (long long)j * N + i] = s[j];
  }
}

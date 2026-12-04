// Mamba-2 mixer kernels (Nemotron-H), F32 arithmetic whatever the model
// dtype. CUDA counterparts of kernels/cpu/mamba2.go; see ops/mamba2.go for
// the math and shapes.
//
// All three read the mixer's input projection in place, rows of W values
//   [ gate: H*P | conv input: H*P + 2*G*N | dt: H ]     (F32 or BF16)
// with H heads of P channels, G groups and N state values per channel.
//
// Built with scripts/nvrtc_ptx.py. Only fixed-width integer types in kernel
// parameters.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float m2_load(const void *p, long long i, int bf16) {
  return bf16 ? __bfloat162float(((const __nv_bfloat16 *)p)[i]) : ((const float *)p)[i];
}

// mamba2_conv_f32: the causal depthwise convolution (kernel 4) with bias and
// SiLU over the projection's conv channels, channels last:
//   out[b, t, c] = silu(bias[c] + sum_j w[c, j] x[b, t - 3 + j, c])
// inputs before t = 0 come from st (B, C, 3), and nst receives the last 3
// inputs. A thread walks M2_SEG tokens of one channel with the window in
// registers, so each input is read once. n = B * ceil(T / M2_SEG) * C threads.
// nst may be st when T <= M2_SEG (one thread then reads and writes a channel's
// state).
#define M2_SEG 64

extern "C" __global__ void mamba2_conv_f32(const void *proj, const float *w, const float *bias, const float *st,
                                           float *nst, float *out, int B, int T, int C, int W, int off, int bf16) {
  const int segs = (T + M2_SEG - 1) / M2_SEG;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)B * segs * C) return;
  const int c = (int)(idx % C);
  const int rest = (int)(idx / C);
  const int b = rest / segs, s = rest % segs;
  const int t0 = s * M2_SEG, t1 = min(T, t0 + M2_SEG);
  const float *sp = st + ((long long)b * C + c) * 3;
  const long long row0 = (long long)b * T, col = off + c;
  float x0, x1, x2;
  if (s == 0) {
    x0 = sp[0], x1 = sp[1], x2 = sp[2];
  } else {
    x0 = m2_load(proj, (row0 + t0 - 3) * W + col, bf16);
    x1 = m2_load(proj, (row0 + t0 - 2) * W + col, bf16);
    x2 = m2_load(proj, (row0 + t0 - 1) * W + col, bf16);
  }
  const float w0 = w[4LL * c], w1 = w[4LL * c + 1], w2 = w[4LL * c + 2], w3 = w[4LL * c + 3];
  const float bc = bias[c];
  for (int t = t0; t < t1; t++) {
    const float x3 = m2_load(proj, (row0 + t) * W + col, bf16);
    const float y = bc + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    out[(row0 + t) * C + c] = y / (1.f + expf(-y));
    x0 = x1, x1 = x2, x2 = x3;
  }
  if (s == segs - 1) {
    float *np = nst + ((long long)b * C + c) * 3;
    np[0] = x0, np[1] = x1, np[2] = x2;
  }
}

// mamba2_scan_f32: the selective state space recurrence. Per batch row and
// head, with the state S (P, N) and the head's group's B_t, C_t (N):
//   dt_t = softplus(dt + dt_bias),  a_t = exp(neg_a dt_t)
//   S <- a_t S + (dt_t x_t) B_t^T
//   y_t = S C_t + D x_t
// The recurrence costs 5 P N H flops a token, about 1 % of the projections'
// for the real sizes, so it is computed directly rather than as state space
// duality's chunk matrices: one launch for a whole prompt, nothing
// materialised, and a result that is bit for bit the same wherever the prompt
// is cut.
//
// One block per (b, h). S stays in registers for the whole sequence: the
// block's threads are ceil(P / 8) groups of 8, group q holding rows
// [8 q, 8 q + 8) and its lane l columns [16 l, 16 l + 16). Values past P or N
// (N <= 128) are zero. Each token then takes 384 FMA-class instructions and 40
// shared-memory reads a thread, and the sum over N is a transposed reduction
// in the 8 lanes: 7 shuffles leave one output row in each lane. Tokens are
// staged 16 at a time in shared memory (16 (P + 2 N + 2) floats).
#define M2_CH 16
#define M2_PT 8
#define M2_NT 16

extern "C" __global__ void __launch_bounds__(256) mamba2_scan_f32(
    const float *xbc, const void *proj, const float *dt_bias, const float *neg_a, const float *D, const float *st,
    float *fin, float *out, int B, int T, int H, int P, int G, int N, int W, int bf16) {
  extern __shared__ float sh[];
  float *xs = sh, *bs = xs + M2_CH * P, *cs = bs + M2_CH * N, *dts = cs + M2_CH * N, *as = dts + M2_CH;
  const int bh = blockIdx.x, b = bh / H, h = bh % H, g = h / (H / G);
  const int tid = threadIdx.x, nth = blockDim.x, lane = tid & 7;
  const int p0 = (tid >> 3) * M2_PT, n0 = lane * M2_NT;
  const unsigned mask = 0xffu << (tid & 24); // this group's lanes in the warp
  const int inner = H * P, C = inner + 2 * G * N;
  const long long sbase = (long long)bh * P * N;

  float s[M2_PT][M2_NT];
#pragma unroll
  for (int i = 0; i < M2_PT; i++)
#pragma unroll
    for (int j = 0; j < M2_NT; j++)
      s[i][j] = (p0 + i < P && n0 + j < N) ? st[sbase + (long long)(p0 + i) * N + n0 + j] : 0.f;

  for (int t0 = 0; t0 < T; t0 += M2_CH) {
    const int nt = min(M2_CH, T - t0);
    const long long row0 = (long long)b * T + t0;
    for (int i = tid; i < nt * P; i += nth) xs[i] = xbc[(row0 + i / P) * C + h * P + i % P];
    for (int i = tid; i < nt * N; i += nth) {
      const float *r = xbc + (row0 + i / N) * C + inner + g * N + i % N;
      bs[i] = r[0];
      cs[i] = r[G * N];
    }
    for (int c = tid; c < nt; c += nth) {
      const float x = m2_load(proj, (row0 + c) * W + inner + C + h, bf16) + dt_bias[h];
      const float d = x > 20.f ? x : log1pf(expf(x));
      dts[c] = d;
      as[c] = expf(neg_a[h] * d);
    }
    __syncthreads();

    for (int c = 0; c < nt; c++) {
      const float a = as[c], dt = dts[c];
      float u[M2_PT], v[M2_PT];
#pragma unroll
      for (int i = 0; i < M2_PT; i++) {
        u[i] = p0 + i < P ? xs[c * P + p0 + i] * dt : 0.f;
        v[i] = 0.f;
      }
#pragma unroll
      for (int j = 0; j < M2_NT; j++) {
        const bool in = n0 + j < N;
        const float bj = in ? bs[c * N + n0 + j] : 0.f, cj = in ? cs[c * N + n0 + j] : 0.f;
#pragma unroll
        for (int i = 0; i < M2_PT; i++) {
          s[i][j] = s[i][j] * a + u[i] * bj;
          v[i] += s[i][j] * cj;
        }
      }
      // Lane l ends with the group's sum of v[l]: each step keeps the half
      // of the rows that l's bit selects and gives the partner the other.
      const bool b2 = lane & 4, b1 = lane & 2, b0 = lane & 1;
      float v4[4], v2[2];
#pragma unroll
      for (int i = 0; i < 4; i++)
        v4[i] = (b2 ? v[i + 4] : v[i]) + __shfl_xor_sync(mask, b2 ? v[i] : v[i + 4], 4);
#pragma unroll
      for (int i = 0; i < 2; i++)
        v2[i] = (b1 ? v4[i + 2] : v4[i]) + __shfl_xor_sync(mask, b1 ? v4[i] : v4[i + 2], 2);
      const float y = (b0 ? v2[1] : v2[0]) + __shfl_xor_sync(mask, b0 ? v2[0] : v2[1], 1);
      const int p = p0 + lane;
      if (p < P) out[(row0 + c) * inner + h * P + p] = y + D[h] * xs[c * P + p];
    }
    __syncthreads(); // the next tokens overwrite the stage
  }
#pragma unroll
  for (int i = 0; i < M2_PT; i++)
#pragma unroll
    for (int j = 0; j < M2_NT; j++)
      if (p0 + i < P && n0 + j < N) fin[sbase + (long long)(p0 + i) * N + n0 + j] = s[i][j];
}

// mamba2_norm_f32: the gated output norm. With v = y silu(gate) over a row's
// I = G * cols channels, out = w v rsqrt(mean(v^2 over the group) + eps), as
// F32 or BF16. One block per (row, group).
extern "C" __global__ void __launch_bounds__(256) mamba2_norm_f32(
    const float *y, const void *proj, const float *w, void *out, long long rows, int I, int G, int W, float eps,
    int bf16, int out_bf16) {
  __shared__ float part[8];
  const long long blk = blockIdx.x, row = blk / G;
  if (row >= rows) return;
  const int g = (int)(blk % G), cols = I / G, base = g * cols;
  const int tid = threadIdx.x, nth = blockDim.x;
  const float *ry = y + row * I + base;
  float acc = 0.f;
  for (int j = tid; j < cols; j += nth) {
    const float z = m2_load(proj, row * W + base + j, bf16);
    const float v = ry[j] * (z / (1.f + expf(-z)));
    acc += v * v;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if ((tid & 31) == 0) part[tid >> 5] = acc;
  __syncthreads();
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) sum += part[i];
  const float rms = rsqrtf(sum / (float)cols + eps);
  for (int j = tid; j < cols; j += nth) {
    const float z = m2_load(proj, row * W + base + j, bf16);
    const float r = w[base + j] * (ry[j] * (z / (1.f + expf(-z))) * rms);
    if (out_bf16) ((__nv_bfloat16 *)out)[row * I + base + j] = __float2bfloat16(r);
    else ((float *)out)[row * I + base + j] = r;
  }
}

// Fused kernels for the Wan video DiT's blocks (models/wan_fused.go): each
// replaces a chain of F32 passes over the (tokens, D) activations between
// the GEMMs, which run without their bias (the next kernel adds it). Each
// writes either F32 (the exact path: F32 GEMMs) or BF16 (the 16-bit path:
// BF16 tensor-core GEMMs with F32 outputs), suffix _f32 / _bf16.
//
// wan_res_ln          the gated residual x' = x + (y + bias)·gate (y
//                     optional), then LayerNorm of x' with an affine or the
//                     AdaLN modulation ·(1 + scale) + shift.
// wan_qk              q or k from its projection: bias, RMSNorm across the
//                     heads (over all D) times gamma, then the interleaved
//                     3-axis RoPE (optional).
// wan_bias            y + bias (v; a cast when bias is null).
// wan_bias_gelu       tanh-GELU(y + bias) (the FFN's middle).
// wan_attn_scale_rows the deferred softmax division of wan's F32
//                     attention, on (B, S, H, Dh) outputs.
// wan_chan_rms        the Wan VAE's channel RMSNorm (+ SiLU) on NCDHW.
//
// Arithmetic follows the unfused ops (F32 throughout, elementwise.cu's
// tanh-GELU, round-to-nearest casts).

#include <cuda_runtime.h>
#include <cuda_bf16.h>

__device__ __forceinline__ void wan_st2(float *p, float a, float b) { *reinterpret_cast<float2 *>(p) = make_float2(a, b); }
__device__ __forceinline__ void wan_st2(__nv_bfloat16 *p, float a, float b) {
  *reinterpret_cast<__nv_bfloat162 *>(p) = __floats2bfloat162_rn(a, b);
}
template <typename T>
__device__ __forceinline__ void wan_st4(T *p, float4 v) {
  wan_st2(p, v.x, v.y);
  wan_st2(p + 2, v.z, v.w);
}

__device__ __forceinline__ float wan_block_sum(float v, float *sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  float s = lane < nw ? sh[lane] : 0.f;
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  return s;
}

#define WAN_SLOTS 5 // float4 slots per thread: cols <= 5 * 4 * 256 = 5120

// One block (256 threads) per row of (rows, cols), cols a multiple of 4 up
// to 5120; row r is batch r / rows_per_batch. When y is set: x' = x + (y +
// bias) · gate[b] (bias, gate optional), written to xout; else x' = x.
// Then out = LN(x') · w + b (w, b optional), then · (1 + scale[b]) +
// shift[b] (optional). Per batch, gate rows are gate_stride apart and scale / shift
// rows mod_stride (pointers already at their chunk).
template <typename T>
__device__ __forceinline__ void wan_res_ln(const float *x, const float *y, const float *bias, const float *gate,
                                           float *xout, const float *w, const float *b, const float *scale,
                                           const float *shift, long gate_stride, long mod_stride, T *out, long rows, int cols,
                                           long rows_per_batch, float eps) {
  __shared__ float sh[32];
  long row = blockIdx.x;
  if (row >= rows) return;
  int n4 = cols / 4;
  long bi = row / rows_per_batch;
  float4 v[WAN_SLOTS];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < WAN_SLOTS; i++) {
    int j = threadIdx.x + i * blockDim.x;
    if (j < n4) {
      long e = row * cols + 4 * j;
      v[i] = *reinterpret_cast<const float4 *>(x + e);
      if (y) {
        float4 u = *reinterpret_cast<const float4 *>(y + e);
        if (bias) {
          float4 t = *reinterpret_cast<const float4 *>(bias + 4 * j);
          u.x += t.x; u.y += t.y; u.z += t.z; u.w += t.w;
        }
        if (gate) {
          float4 g = *reinterpret_cast<const float4 *>(gate + bi * gate_stride + 4 * j);
          u.x *= g.x; u.y *= g.y; u.z *= g.z; u.w *= g.w;
        }
        v[i].x += u.x; v[i].y += u.y; v[i].z += u.z; v[i].w += u.w;
        *reinterpret_cast<float4 *>(xout + e) = v[i];
      }
      s += v[i].x + v[i].y + v[i].z + v[i].w;
    }
  }
  float mean = wan_block_sum(s, sh) / (float)cols;
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < WAN_SLOTS; i++) {
    int j = threadIdx.x + i * blockDim.x;
    if (j < n4) {
      float a = v[i].x - mean, c = v[i].y - mean, d = v[i].z - mean, e = v[i].w - mean;
      q += a * a + c * c + d * d + e * e;
    }
  }
  float inv = rsqrtf(wan_block_sum(q, sh) / (float)cols + eps);
  const float *sc = scale ? scale + bi * mod_stride : nullptr;
  const float *sf = shift ? shift + bi * mod_stride : nullptr;
#pragma unroll
  for (int i = 0; i < WAN_SLOTS; i++) {
    int j = threadIdx.x + i * blockDim.x;
    if (j < n4) {
      float z[4] = {(v[i].x - mean) * inv, (v[i].y - mean) * inv, (v[i].z - mean) * inv, (v[i].w - mean) * inv};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        int c = 4 * j + k;
        if (w) z[k] = z[k] * w[c] + b[c];
        if (sc) z[k] = z[k] * (sc[c] + 1.0f) + sf[c];
      }
      wan_st4(out + row * cols + 4 * j, make_float4(z[0], z[1], z[2], z[3]));
    }
  }
}

#define WAN_RES_LN(name, T) \
  extern "C" __global__ void __launch_bounds__(256) name(const float *x, const float *y, const float *bias, \
  const float *gate, float *xout, const float *w, const float *b, const float *scale, const float *shift, \
  long gate_stride, long mod_stride, T *out, long rows, int cols, long rows_per_batch, float eps) { \
    wan_res_ln<T>(x, y, bias, gate, xout, w, b, scale, shift, gate_stride, mod_stride, out, rows, cols, rows_per_batch, eps); \
  }
WAN_RES_LN(wan_res_ln_f32, float)
WAN_RES_LN(wan_res_ln_bf16, __nv_bfloat16)

#define WAN_PAIRS 10 // float2 slots per thread: cols <= 2 * 10 * 256 = 5120

// One block (256 threads) per row of y (rows, cols) F32: z = y + bias
// (optional), z · rsqrt(mean(z²) + eps) · gamma over the whole row (the
// heads together), then, when cos is set, each interleaved pair (2i, 2i+1)
// of a head of dh turned by the tables cos / sin (S, dh) of the row's
// token r % S: (z0·c − z1·s, z1·c + z0·s). cols even, up to 5120.
template <typename T>
__device__ __forceinline__ void wan_qk(const float *y, const float *bias, const float *gamma, const float *cos,
                                       const float *sin, T *out, long rows, int cols, int dh, long S, float eps) {
  __shared__ float sh[32];
  long row = blockIdx.x;
  if (row >= rows) return;
  int n2 = cols / 2;
  float2 v[WAN_PAIRS];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < WAN_PAIRS; i++) {
    int j = threadIdx.x + i * blockDim.x;
    if (j < n2) {
      v[i] = *reinterpret_cast<const float2 *>(y + row * cols + 2 * j);
      if (bias) {
        float2 t = *reinterpret_cast<const float2 *>(bias + 2 * j);
        v[i].x += t.x;
        v[i].y += t.y;
      }
      s += v[i].x * v[i].x + v[i].y * v[i].y;
    }
  }
  float inv = rsqrtf(wan_block_sum(s, sh) / (float)cols + eps);
  long tok = row % S;
#pragma unroll
  for (int i = 0; i < WAN_PAIRS; i++) {
    int j = threadIdx.x + i * blockDim.x;
    if (j < n2) {
      int c = 2 * j;
      float a = v[i].x * inv * gamma[c], b = v[i].y * inv * gamma[c + 1];
      if (cos) {
        long t = tok * dh + c % dh;
        float cs = cos[t], sn = sin[t];
        float a2 = a * cs - b * sn;
        b = b * cs + a * sn;
        a = a2;
      }
      wan_st2(out + row * cols + c, a, b);
    }
  }
}

#define WAN_QK(name, T) \
  extern "C" __global__ void __launch_bounds__(256) name(const float *y, const float *bias, const float *gamma, \
  const float *cos, const float *sin, T *out, long rows, int cols, int dh, long S, float eps) { \
    wan_qk<T>(y, bias, gamma, cos, sin, out, rows, cols, dh, S, eps); \
  }
WAN_QK(wan_qk_f32, float)
WAN_QK(wan_qk_bf16, __nv_bfloat16)

__device__ __forceinline__ float wan_gelu(float av) {
  return 0.5f * av * (1.0f + tanhf(0.7978845608028654f * (av + 0.044715f * av * av * av)));
}

// out = (y + bias), or tanh-GELU of it with gelu set, over (n / cols, cols),
// cols a multiple of 4; bias (cols) optional.
template <typename T>
__device__ __forceinline__ void wan_bias_act(const float *y, const float *bias, T *out, long n, int cols, bool gelu) {
  long i = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  float4 v = *reinterpret_cast<const float4 *>(y + i);
  if (bias) {
    float4 b = *reinterpret_cast<const float4 *>(bias + i % cols);
    v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
  }
  if (gelu) {
    v.x = wan_gelu(v.x); v.y = wan_gelu(v.y); v.z = wan_gelu(v.z); v.w = wan_gelu(v.w);
  }
  wan_st4(out + i, v);
}

#define WAN_BIAS(name, T, G) \
  extern "C" __global__ void name(const float *y, const float *bias, T *out, long n, int cols) { \
    wan_bias_act<T>(y, bias, out, n, cols, G); \
  }
WAN_BIAS(wan_bias_f32, float, false)
WAN_BIAS(wan_bias_bf16, __nv_bfloat16, false)
WAN_BIAS(wan_bias_gelu_f32, float, true)
WAN_BIAS(wan_bias_gelu_bf16, __nv_bfloat16, true)

// The softmax division for query rows [off, off + m) of every (batch b,
// head h): out (B, Sq, H, dh) row (b, off + r, h) /= sums[(h·B + b)·m + r].
extern "C" __global__ void wan_attn_scale_rows(float *out, const float *sums, long B, long m, int H, int dh, long Sq,
                                               long off) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)H * B * m * dh) return;
  int d = (int)(i % dh);
  long r = (i / dh) % m;
  long hb = i / ((long)dh * m);
  long h = hb / B, b = hb % B;
  out[((b * Sq + off + r) * H + h) * dh + d] *= 1.0f / sums[hb * m + r];
}

// wan_flash_f32: exact-F32 FlashAttention (online softmax, nothing of the
// (Sq, Sk) scores in memory) for head dim 128 on the projections' layout:
// q / o (B, Sq, H, 128), k / v (B, Sk, H, 128); out row = softmax(scale ·
// q·Kᵀ) V. A block (256 threads, 16 x 16) owns 64 query rows of one (batch,
// head): Q staged once in shared memory, then K and V tiles of 64 keys in
// turn through one buffer (each fetched into registers a phase ahead). Thread (tx, ty) computes the scores of rows
// ty + 16i and keys tx + 16j (i, j < 4) from float4 shared loads, keeps the
// rows' running max / sum, writes its probabilities to shared memory and
// accumulates the output rows ty + 16i, columns 4tx..4tx+3 and
// 64+4tx..64+4tx+3. F32 FMAs throughout; exp2 of log2e-scaled scores.
#define WF_BQ 64
#define WF_BK 64
#define WF_D 128
#define WF_LD (WF_D + 4)  // Q / K / V row stride in shared memory (floats)
#define WF_PLD (WF_BK + 16) // P row stride: half-warps land on different banks
#define WF_SMEM_FLOATS (2 * WF_BQ * WF_LD + WF_BQ * WF_PLD)

// One 64 x 128 tile of rows [k0, k0 + 64) (zero past S) into registers:
// thread tid holds float4 n of row (tid + 256n) / 32, column 4·((tid + 256n) % 32).
__device__ __forceinline__ void wf_fetch(float4 *reg, const float *base, int k0, int S, long ld, int tid) {
#pragma unroll
  for (int n = 0; n < 8; n++) {
    int i = tid + 256 * n, r = i >> 5, c = (i & 31) * 4;
    reg[n] = k0 + r < S ? *reinterpret_cast<const float4 *>(base + (long)(k0 + r) * ld + c) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

__device__ __forceinline__ void wf_store(float *KV, const float4 *reg, int tid) {
#pragma unroll
  for (int n = 0; n < 8; n++) {
    int i = tid + 256 * n, r = i >> 5, c = (i & 31) * 4;
    *reinterpret_cast<float4 *>(KV + r * WF_LD + c) = reg[n];
  }
}

extern "C" __global__ void __launch_bounds__(256)
wan_flash_f32(const float *Q, const float *K, const float *V, float *O, int Sq, int Sk, int H, float scale_log2) {
  extern __shared__ float wf_smem[];
  float *Qs = wf_smem, *KV = wf_smem + WF_BQ * WF_LD, *Ps = wf_smem + 2 * WF_BQ * WF_LD;
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const long ld = (long)H * WF_D;
  const int q0 = blockIdx.x * WF_BQ;
  const float *Qb = Q + ((long)b * Sq * H + h) * WF_D;
  const float *Kb = K + ((long)b * Sk * H + h) * WF_D;
  const float *Vb = V + ((long)b * Sk * H + h) * WF_D;
  float *Ob = O + ((long)b * Sq * H + h) * WF_D;
  // The 64 x 128 Q tile (rows past Sq zero).
  for (int i = tid; i < WF_BQ * (WF_D / 4); i += 256) {
    int r = i / (WF_D / 4), c = (i % (WF_D / 4)) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (q0 + r < Sq) v = *reinterpret_cast<const float4 *>(Qb + (q0 + r) * ld + c);
    *reinterpret_cast<float4 *>(Qs + r * WF_LD + c) = v;
  }
  float m[4], l[4], acc[4][8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    m[i] = -INFINITY;
    l[i] = 0.f;
#pragma unroll
    for (int c = 0; c < 8; c++) acc[i][c] = 0.f;
  }
  // Each tile is fetched into registers one phase ahead (K during the
  // previous P·V, V during the scores) and stored to shared memory after.
  float4 pre[8];
  wf_fetch(pre, Kb, 0, Sk, ld, tid);
  for (int k0 = 0; k0 < Sk; k0 += WF_BK) {
    __syncthreads(); // the previous V tile is consumed (and Q is staged)
    wf_store(KV, pre, tid);
    __syncthreads();
    wf_fetch(pre, Vb, k0, Sk, ld, tid);
    float s[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) s[i][j] = 0.f;
#pragma unroll 4
    for (int d = 0; d < WF_D; d += 4) {
      float4 q[4], k[4];
#pragma unroll
      for (int i = 0; i < 4; i++) q[i] = *reinterpret_cast<const float4 *>(Qs + (ty + 16 * i) * WF_LD + d);
#pragma unroll
      for (int j = 0; j < 4; j++) k[j] = *reinterpret_cast<const float4 *>(KV + (tx + 16 * j) * WF_LD + d);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          s[i][j] = fmaf(q[i].x, k[j].x, s[i][j]);
          s[i][j] = fmaf(q[i].y, k[j].y, s[i][j]);
          s[i][j] = fmaf(q[i].z, k[j].z, s[i][j]);
          s[i][j] = fmaf(q[i].w, k[j].w, s[i][j]);
        }
    }
    // Online softmax per row (its 64 keys sit on the 16 lanes of a half-warp).
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        s[i][j] = k0 + tx + 16 * j < Sk ? s[i][j] * scale_log2 : -INFINITY;
        mx = fmaxf(mx, s[i][j]);
      }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      float mn = fmaxf(m[i], mx);
      float corr = exp2f(m[i] - mn);
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float p = exp2f(s[i][j] - mn);
        sum += p;
        Ps[(ty + 16 * i) * WF_PLD + tx + 16 * j] = p;
      }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      l[i] = l[i] * corr + sum;
      m[i] = mn;
#pragma unroll
      for (int c = 0; c < 8; c++) acc[i][c] *= corr;
    }
    __syncthreads(); // P written, K consumed
    wf_store(KV, pre, tid);
    __syncthreads();
    if (k0 + WF_BK < Sk) wf_fetch(pre, Kb, k0 + WF_BK, Sk, ld, tid);
#pragma unroll 2
    for (int kk = 0; kk < WF_BK; kk += 4) {
      float4 p[4];
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = *reinterpret_cast<const float4 *>(Ps + (ty + 16 * i) * WF_PLD + kk);
#pragma unroll
      for (int u = 0; u < 4; u++) {
        float4 v0 = *reinterpret_cast<const float4 *>(KV + (kk + u) * WF_LD + 4 * tx);
        float4 v1 = *reinterpret_cast<const float4 *>(KV + (kk + u) * WF_LD + 64 + 4 * tx);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float pv = u == 0 ? p[i].x : u == 1 ? p[i].y : u == 2 ? p[i].z : p[i].w;
          acc[i][0] = fmaf(pv, v0.x, acc[i][0]);
          acc[i][1] = fmaf(pv, v0.y, acc[i][1]);
          acc[i][2] = fmaf(pv, v0.z, acc[i][2]);
          acc[i][3] = fmaf(pv, v0.w, acc[i][3]);
          acc[i][4] = fmaf(pv, v1.x, acc[i][4]);
          acc[i][5] = fmaf(pv, v1.y, acc[i][5]);
          acc[i][6] = fmaf(pv, v1.z, acc[i][6]);
          acc[i][7] = fmaf(pv, v1.w, acc[i][7]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int r = q0 + ty + 16 * i;
    if (r >= Sq) continue;
    float inv = 1.0f / l[i];
    float *o = Ob + r * ld;
    *reinterpret_cast<float4 *>(o + 4 * tx) = make_float4(acc[i][0] * inv, acc[i][1] * inv, acc[i][2] * inv, acc[i][3] * inv);
    *reinterpret_cast<float4 *>(o + 64 + 4 * tx) =
        make_float4(acc[i][4] * inv, acc[i][5] * inv, acc[i][6] * inv, acc[i][7] * inv);
  }
}

// The Wan VAE's channel RMSNorm (WanRMS_norm: F.normalize over dim 1 ·
// √C · gamma) on (N, C, S) with S = T·H·W, without the permutes to and from
// channels-last: one thread per (n, s) walks the C channels S apart (warps
// read consecutive s, coalesced), out = x · rsqrt(mean_c x² + eps) · gamma
// [c], then SiLU with silu set (the res blocks' and the head's norm ->
// SiLU), at F32 or BF16 (the next convolution's input). Grid (S / 256, N).
template <typename T>
__device__ __forceinline__ void wan_chan_rms(const float *x, const float *gamma, T *out, long S, int C, float eps,
                                             int silu) {
  long s = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= S) return;
  long base = (long)blockIdx.y * C * S + s;
  float ss = 0.f;
  for (int c = 0; c < C; c++) {
    float v = x[base + (long)c * S];
    ss += v * v;
  }
  float r = rsqrtf(ss / (float)C + eps);
  for (int c = 0; c < C; c++) {
    long i = base + (long)c * S;
    float v = x[i] * r * gamma[c];
    if (silu) v = v / (1.0f + expf(-v));
    if constexpr (sizeof(T) == 4) {
      out[i] = v;
    } else {
      out[i] = __float2bfloat16_rn(v);
    }
  }
}

extern "C" __global__ void wan_chan_rms_f32(const float *x, const float *gamma, float *out, long S, int C, float eps,
                                            int silu) {
  wan_chan_rms<float>(x, gamma, out, S, C, eps, silu);
}
extern "C" __global__ void wan_chan_rms_bf16(const float *x, const float *gamma, __nv_bfloat16 *out, long S, int C,
                                             float eps, int silu) {
  wan_chan_rms<__nv_bfloat16>(x, gamma, out, S, C, eps, silu);
}

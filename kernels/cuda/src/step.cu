// The decode step of the Qwen 3.5 / Qwen4 family in fused kernels
// (internal/qstep, models/qwen_step.go): a layer is 13 (Gated DeltaNet) or 17
// (attention) launches instead of 40 to 50. A step takes T tokens (1 for plain
// decoding, up to 8 for a speculative window): a dense weight is read once for
// all of them. Activations are BF16 and every stage rounds to BF16 where the
// separate ops do, except that the routed experts' sum is rounded once.
//
// Programmatic dependent launch (compute capability 9.0 and newer): a kernel
// may start while the one before it still runs; its blocks take their places
// (and the GEMVs read their first weights) and then wait for it (STEP_WAIT).
// Every kernel waits before it touches anything an earlier launch writes, and
// lets the next one start at once (STEP_NEXT); a kernel ends only after its
// own wait, so the order of the whole stream holds. The two marks are comments
// in the PTX, which is built for 8.0: kernels/cuda/step.go puts the
// instructions there on cards that have them.
//
// NT, in the names' _t1 / _t2 / _t8, is the window a kernel holds
// registers for; T <= NT tokens run.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define STEP_WAIT() asm volatile("//STEP_WAIT" ::: "memory")
#define STEP_NEXT() asm volatile("//STEP_NEXT" ::: "memory")

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float st_f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 st_b(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float st_r(float v) { return st_f(st_b(v)); } // rounded to BF16
__device__ __forceinline__ float st_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float st_silu(float v) { return v / (1.0f + expf(-v)); }

__device__ __forceinline__ float st_wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// The sum of v over the block; red holds a float per warp.
__device__ __forceinline__ float st_bsum(float v, float *red) {
  v = st_wsum(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  const int lane = threadIdx.x & 31;
  v = lane < (int)(blockDim.x >> 5) ? red[lane] : 0.f;
  v = st_wsum(v);
  __syncthreads();
  return v;
}

// Eight BF16 values (16 bytes) as floats.
__device__ __forceinline__ void st_un8(const uint4 u, float *f) {
  f[0] = __uint_as_float(u.x << 16);
  f[1] = __uint_as_float(u.x & 0xffff0000u);
  f[2] = __uint_as_float(u.y << 16);
  f[3] = __uint_as_float(u.y & 0xffff0000u);
  f[4] = __uint_as_float(u.z << 16);
  f[5] = __uint_as_float(u.z & 0xffff0000u);
  f[6] = __uint_as_float(u.w << 16);
  f[7] = __uint_as_float(u.w & 0xffff0000u);
}

// ---------------------------------------------------------------------------
// Dense rows. A weight is BF16 (WF 0) or int8 with an F32 scale a row (WF 1);
// a lane takes 16 bytes of a row at a time: 8 or 16 values.

template <int WF> struct StFmt;
template <> struct StFmt<0> {
  enum { C = 8 };
  static __device__ __forceinline__ void act(const bf16 *x, float *f) { st_un8(*reinterpret_cast<const uint4 *>(x), f); }
  static __device__ __forceinline__ float dot(const uint4 w, const float *x) {
    float f[8];
    st_un8(w, f);
    float a = f[0] * x[0];
#pragma unroll
    for (int i = 1; i < 8; i++) a += f[i] * x[i];
    return a;
  }
};

// Byte i of u (int8 with its top bit flipped) as a float: 2^23 + byte, less
// 2^23 + 128.
template <int I> __device__ __forceinline__ float st_i8(unsigned u) {
  return __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u + I)) - 8388736.0f;
}

template <> struct StFmt<1> {
  enum { C = 16 };
  static __device__ __forceinline__ void act(const bf16 *x, float *f) {
    st_un8(reinterpret_cast<const uint4 *>(x)[0], f);
    st_un8(reinterpret_cast<const uint4 *>(x)[1], f + 8);
  }
  static __device__ __forceinline__ float dot4(unsigned w, const float *x) {
    w ^= 0x80808080u;
    return st_i8<0>(w) * x[0] + st_i8<1>(w) * x[1] + st_i8<2>(w) * x[2] + st_i8<3>(w) * x[3];
  }
  static __device__ __forceinline__ float dot(const uint4 w, const float *x) {
    float a = dot4(w.x, x);
    a += dot4(w.y, x + 4);
    a += dot4(w.z, x + 8);
    a += dot4(w.w, x + 12);
    return a;
  }
};

// The int8 form of a BF16 weight, for the decode step only: every row over its
// largest value / 127. A block a row.
extern "C" __global__ void step_quant8(const bf16 *w, signed char *out, float *scale, int K) {
  __shared__ float red[32];
  STEP_NEXT();
  STEP_WAIT();
  w += (long long)blockIdx.x * K;
  out += (long long)blockIdx.x * K;
  float m = 0.f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) m = fmaxf(m, fabsf(st_f(w[i])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  for (int i = 0; i < (int)(blockDim.x >> 5); i++) m = fmaxf(m, red[i]);
  const float s = m > 0.f ? m / 127.0f : 1.0f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) out[i] = (signed char)max(-127, min(127, (int)rintf(st_f(w[i]) / s)));
  if (threadIdx.x == 0) scale[blockIdx.x] = s;
}

// Up to ST_SEGS weights (N, K) against the same activations, their outputs
// side by side in the rows of y (stride values a token). op: what a row's value v goes through.
#define ST_SEGS 5
#define ST_OP_NONE 0
#define ST_OP_GATE 1   // silu(v * c), v and v * c rounded (the hyper-connections' low-rank gate)
#define ST_OP_INJECT 2 // 2 * sigmoid(v * c), each step rounded (their injection weights)
struct StSeg {
  const void *w;
  const float *scale; // int8: the rows' scales
  int n, op;
};
struct StSegs {
  StSeg s[ST_SEGS];
};

__device__ __forceinline__ float st_post(float v, int op, float c) {
  v = st_r(v);
  if (op == ST_OP_GATE) return st_r(st_silu(st_r(v * c)));
  if (op == ST_OP_INJECT) return st_r(2.0f * st_r(st_sigmoid(st_r(v * c))));
  return v;
}

// A group of P warps computes R output rows, each warp a P-th of the columns;
// the grid covers sum(n) / (R * groups a block). Rows of 8192 columns are split
// so that no warp waits for memory more than once or twice. A lane has U pieces
// of every row in flight. y BF16, or F32: the logits, not rounded (BF16 has
// steps of 0.125 at 16 to 32, where the largest ones tie).
template <int WF, int NT, int R, int P, int U>
__device__ __forceinline__ void st_gemv(const bf16 *x, const StSegs &segs, int nseg, int K, int T, int total, int stride,
                                        void *y, int outF32, float c) {
  typedef StFmt<WF> F;
  enum { XC = F::C / 8 };
  __shared__ float parts[P > 1 ? 8 * NT * R : 1];
  const int wb = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int group = wb / P, part = wb % P;
  const int row0 = (blockIdx.x * (nw / P) + group) * R, nc = K / F::C / P;
  const uint4 *wr[R];
  int at[R], seg[R];
  uint4 wv[U][R], xv[U][NT][XC];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r, s = 0;
    wr[r] = nullptr;
    at[r] = row;
    seg[r] = 0;
    if (row < total) {
      while (s < nseg - 1 && row >= segs.s[s].n) {
        row -= segs.s[s].n;
        s++;
      }
      at[r] = row;
      seg[r] = s;
      wr[r] = reinterpret_cast<const uint4 *>(segs.s[s].w) + ((long long)row * P + part) * nc;
#pragma unroll
      for (int u = 0; u < U; u++)
        if (lane + 32 * u < nc) wv[u][r] = __ldg(wr[r] + lane + 32 * u);
    }
  }
  STEP_NEXT();
  STEP_WAIT();
  float acc[NT][R];
#pragma unroll
  for (int t = 0; t < NT; t++)
#pragma unroll
    for (int r = 0; r < R; r++) acc[t][r] = 0.f;
  x += part * nc * F::C;
  for (int i = lane; i < nc; i += 32 * U) {
    if (i != lane) {
#pragma unroll
      for (int u = 0; u < U; u++)
        if (i + 32 * u < nc) {
#pragma unroll
          for (int r = 0; r < R; r++)
            if (wr[r]) wv[u][r] = __ldg(wr[r] + i + 32 * u);
        }
    }
#pragma unroll
    for (int u = 0; u < U; u++)
      if (i + 32 * u < nc) {
#pragma unroll
        for (int t = 0; t < NT; t++)
          if (NT == 1 || t < T) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (long long)t * K) + (i + 32 * u) * XC;
#pragma unroll
            for (int q = 0; q < XC; q++) xv[u][t][q] = xp[q];
          }
      }
#pragma unroll
    for (int u = 0; u < U; u++)
      if (i + 32 * u < nc) {
#pragma unroll
        for (int t = 0; t < NT; t++)
          if (NT == 1 || t < T) {
            float xf[F::C];
#pragma unroll
            for (int q = 0; q < XC; q++) st_un8(xv[u][t][q], xf + 8 * q);
#pragma unroll
            for (int r = 0; r < R; r++)
              if (wr[r]) acc[t][r] += F::dot(wv[u][r], xf);
          }
      }
  }
#pragma unroll
  for (int t = 0; t < NT; t++)
    if (NT == 1 || t < T) {
#pragma unroll
      for (int r = 0; r < R; r++) {
        acc[t][r] = st_wsum(acc[t][r]);
        if (P > 1 && lane == 0) parts[(wb * NT + t) * R + r] = acc[t][r];
      }
    }
  if (P > 1) __syncthreads();
  if (lane != 0 || part != 0) return;
#pragma unroll
  for (int t = 0; t < NT; t++) {
    if (NT > 1 && t >= T) break;
#pragma unroll
    for (int r = 0; r < R; r++) {
      if (wr[r]) {
        float v = acc[t][r];
#pragma unroll
        for (int p = 1; p < P; p++) v += parts[((wb + p) * NT + t) * R + r];
        const StSeg &s = segs.s[seg[r]];
        if (WF == 1) v *= s.scale[at[r]];
        const long long o = (long long)t * stride + row0 + r;
        if (outF32) reinterpret_cast<float *>(y)[o] = v;
        else reinterpret_cast<bf16 *>(y)[o] = st_b(st_post(v, s.op, c));
      }
    }
  }
}

// _r1: one row a warp; _r4: four; _wide: one row for eight warps.
#define ST_GEMV(NT, name, R, P, U, WF, fmt)                                                                            \
  extern "C" __global__ void step_gemv_##fmt##_##name##_t##NT(const bf16 *x, StSegs segs, int nseg, int K, int T,       \
                                                              int total, int stride, void *y, int outF32, float c) {   \
    st_gemv<WF, NT, R, P, U>(x, segs, nseg, K, T, total, stride, y, outF32, c);                                        \
  }
#define ST_GEMVS(NT, U4)                                                                                               \
  ST_GEMV(NT, r1, 1, 1, 4, 0, bf16)                                                                                    \
  ST_GEMV(NT, r4, 4, 1, U4, 0, bf16)                                                                                   \
  ST_GEMV(NT, wide, 1, 8, 4, 0, bf16)                                                                                  \
  ST_GEMV(NT, r1, 1, 1, 4, 1, i8)                                                                                      \
  ST_GEMV(NT, r4, 4, 1, U4, 1, i8)                                                                                     \
  ST_GEMV(NT, wide, 1, 8, 2, 1, i8)
ST_GEMVS(1, 2)
ST_GEMVS(2, 2)
ST_GEMVS(8, 1)

// ---------------------------------------------------------------------------
// The streams of the hyper-connections (S = 1: a plain residual stream), in
// F32: 80 sums a token would each round them to BF16 again.

// The embedding rows of T ids, in every stream: h (T, S, D). A block a token.
extern "C" __global__ void step_embed(const long long *ids, const bf16 *table, float *h, int S, int D) {
  STEP_NEXT();
  STEP_WAIT();
  const int t = blockIdx.x;
  const bf16 *row = table + ids[t] * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = st_f(row[d]);
    for (int s = 0; s < S; s++) h[((long long)t * S + s) * D + d] = v;
  }
}

#define ST_NORM_VALUES 12 // a thread's values of a stream: D <= 12 * 256
// One block per token and stream (256 threads): the output x (T, D) of the
// block before is added to the stream h (T, S, D) in place, times the stream's
// weight w (T, at nw values a token; null: 1); x null: nothing to add. Then the stream's RMSNorm times its weight, in F32 (n; may
// be null) and BF16 (flat).
extern "C" __global__ void step_norm(float *h, const bf16 *x, const bf16 *w, int nw, const float *weight, float *n,
                                                bf16 *flat, int S, int D, float eps) {
  __shared__ float red[32];
  STEP_NEXT();
  STEP_WAIT();
  const int b = blockIdx.x, t = b / S, s = b % S;
  const float *wr = weight + (long long)s * D;
  float *hs = h + (long long)b * D;
  const float iw = x && w ? st_f(w[t * nw + s]) : 1.0f;
  float v[ST_NORM_VALUES], p[ST_NORM_VALUES], ws[ST_NORM_VALUES], ss = 0.f;
  // Every load is under way before the first store.
#pragma unroll
  for (int k = 0; k < ST_NORM_VALUES; k++) {
    const int d = threadIdx.x + k * blockDim.x;
    v[k] = p[k] = ws[k] = 0.f;
    if (d < D) {
      v[k] = hs[d];
      ws[k] = wr[d];
      if (x) p[k] = st_f(x[(long long)t * D + d]);
    }
  }
  if (x) {
#pragma unroll
    for (int k = 0; k < ST_NORM_VALUES; k++) {
      const int d = threadIdx.x + k * blockDim.x;
      if (d < D) {
        v[k] += p[k] * iw;
        hs[d] = v[k];
      }
    }
  }
#pragma unroll
  for (int k = 0; k < ST_NORM_VALUES; k++) ss += v[k] * v[k];
  const float r = rsqrtf(st_bsum(ss, red) / (float)D + eps);
#pragma unroll
  for (int k = 0; k < ST_NORM_VALUES; k++) {
    const int d = threadIdx.x + k * blockDim.x;
    if (d < D) {
      const float y = v[k] * r * 1.0f * ws[k];
      if (n) n[(long long)b * D + d] = y;
      flat[(long long)b * D + d] = st_b(y);
    }
  }
}

// The gated mean of the streams: g (T, gs values a token, the first K the
// low-rank gate), up weight (S * D, K), n (T, S, D): out (T, D) = mean over s
// of sigmoid(up[s, d] . g) * n[s, d]. A warp per d, S <= 4.
template <int WF, int NT>
__device__ __forceinline__ void st_mix(const bf16 *g, int gs, const void *w, const float *scale, const float *n, bf16 *out,
                                       int S, int D, int K, int T) {
  typedef StFmt<WF> F;
  const int d = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int nc = K / F::C;
  if (d >= D) {
    STEP_NEXT();
    STEP_WAIT();
    return;
  }
  const uint4 *wp = reinterpret_cast<const uint4 *>(w);
  uint4 wv[4];
#pragma unroll
  for (int s = 0; s < 4; s++)
    if (s < S && lane < nc) wv[s] = __ldg(wp + ((long long)s * D + d) * nc + lane);
  STEP_NEXT();
  STEP_WAIT();
  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; t++)
#pragma unroll
    for (int s = 0; s < 4; s++) acc[t][s] = 0.f;
  for (int i = lane; i < nc; i += 32) {
    if (i != lane) {
#pragma unroll
      for (int s = 0; s < 4; s++)
        if (s < S) wv[s] = __ldg(wp + ((long long)s * D + d) * nc + i);
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
      if (NT > 1 && t >= T) break;
      float xf[F::C];
      F::act(g + (long long)t * gs + i * F::C, xf);
#pragma unroll
      for (int s = 0; s < 4; s++)
        if (s < S) acc[t][s] += F::dot(wv[s], xf);
    }
  }
#pragma unroll
  for (int t = 0; t < NT; t++) {
    if (NT > 1 && t >= T) break;
    float sum = 0.f;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      if (s < S) {
        float v = st_wsum(acc[t][s]);
        if (lane == 0) {
          if (WF == 1) v *= scale[s * D + d];
          sum += st_r(st_sigmoid(st_r(v))) * n[((long long)t * S + s) * D + d];
        }
      }
    }
    if (lane == 0) out[(long long)t * D + d] = st_b(sum * (1.0f / (float)S));
  }
}

#define ST_MIX(NT, WF, fmt)                                                                                            \
  extern "C" __global__ void step_mix_##fmt##_t##NT(const bf16 *g, int gs, const void *w, const float *scale, \
                                                               const float *n, bf16 *out, int S, int D, int K, int T) { \
    st_mix<WF, NT>(g, gs, w, scale, n, out, S, D, K, T);                                                              \
  }
ST_MIX(1, 0, bf16)
ST_MIX(2, 0, bf16)
ST_MIX(8, 0, bf16)
ST_MIX(1, 1, i8)
ST_MIX(2, 1, i8)
ST_MIX(8, 1, i8)

// ---------------------------------------------------------------------------
// Gated DeltaNet: the short convolution, the delta rule and the gated output
// norm. p (T, cols) holds the four projections side by side: q, k, v (C =
// 2 Hk dk + Hv dv channels), z (Hv dv), b (Hv), a (Hv).
#define ST_MAX_DK 128
#define ST_MAX_TAPS 4
struct StDelta {
  const bf16 *p;
  const float *convW;  // (C, taps)
  float *conv;         // (C, taps - 1) the inputs before these tokens
  float *rec;          // (Hv, dk, dv)
  const float *dtBias; // (Hv)
  const float *negA;   // (Hv)
  const float *norm;   // (dv)
  bf16 *out;           // (T, Hv * dv)
  float *save;         // null: the states advance in place. Else they stay and
                       // step_delta_commit advances them from what is saved here:
                       // per token k (Hk, dk) normed, delta (Hv, dv), decay (Hv)
  int T, cols, Hk, Hv, dk, dv, taps, tiled, silu;
  float eps;
};

// One block per key head, with the Hv / Hk value heads that read it; thread j
// owns column j % dv of value head j / dv, its state in registers. Shared: q
// and k of the T tokens.
// The loops over a key's dims unroll whole, so that the state stays in
// registers.
#define ST_DIMS(i) (int i = 0; i < ST_MAX_DK; i++) if (i < dk)
extern "C" __global__ void __launch_bounds__(256) step_delta(StDelta a) {
  extern __shared__ float sh[]; // (T, 2, dk)
  __shared__ float red[8];
  const int kh = blockIdx.x, tid = threadIdx.x, dk = a.dk, dv = a.dv, T = a.T;
  const int G = a.Hv / a.Hk, per = max(1, min(G, (int)blockDim.x / dv));
  const int C = 2 * a.Hk * dk + a.Hv * dv, lag = a.taps - 1, j = tid % dv;
  // q and k of channel i of 2 dk, and the value column of group g.
  #define ST_QK(i) ((i < dk ? 0 : a.Hk * dk) + kh * dk + i % dk)
  #define ST_HEAD(g) (a.tiled ? kh + (g) * a.Hk : kh * G + (g))
  // The weights are read while the launch before may still run.
  float qw[2][ST_MAX_TAPS], w[ST_MAX_TAPS], dtb = 0.f, nega = 0.f, nw = 0.f;
#pragma unroll
  for (int z = 0; z < 2; z++)
#pragma unroll
    for (int q = 0; q < ST_MAX_TAPS; q++) {
      const int i = tid + z * blockDim.x;
      qw[z][q] = i < 2 * dk && q < a.taps ? __ldg(a.convW + ST_QK(i) * a.taps + q) : 0.f;
    }
  const bool one = per >= G; // the value heads of the block in one go
  if (one && tid / dv < G) {
    const int h = ST_HEAD(tid / dv);
#pragma unroll
    for (int q = 0; q < ST_MAX_TAPS; q++) w[q] = q < a.taps ? __ldg(a.convW + (2 * a.Hk * dk + h * dv + j) * a.taps + q) : 0.f;
    dtb = __ldg(a.dtBias + h);
    nega = __ldg(a.negA + h);
    nw = __ldg(a.norm + j);
  }
  STEP_NEXT();
  STEP_WAIT();
  float s[ST_MAX_DK], st[ST_MAX_TAPS - 1];
  if (one && tid / dv < G) { // the state, ahead of the work on q and k
    const int h = ST_HEAD(tid / dv), c = 2 * a.Hk * dk + h * dv + j;
#pragma unroll
    for ST_DIMS(i) s[i] = a.rec[((long long)h * dk + i) * dv + j];
#pragma unroll
    for (int q = 0; q < ST_MAX_TAPS - 1; q++) st[q] = q < lag ? a.conv[c * lag + q] : 0.f;
  }
  // q and k: the convolution, SiLU. dk <= 128: at most two channels a thread
  // of 256, and fewer threads than that only run in tests.
#pragma unroll
  for (int z = 0; z < 2; z++) {
    const int i = tid + z * blockDim.x;
    if (i < 2 * dk) {
      const int c = ST_QK(i);
      float sq[ST_MAX_TAPS - 1];
#pragma unroll
      for (int q = 0; q < ST_MAX_TAPS - 1; q++) sq[q] = q < lag ? a.conv[c * lag + q] : 0.f;
      for (int t = 0; t < T; t++) {
        const float x = st_f(a.p[(long long)t * a.cols + c]);
        float y = 0.f;
#pragma unroll
        for (int q = 0; q < ST_MAX_TAPS - 1; q++)
          if (q < lag) y += qw[z][q] * sq[q];
        y += (lag == 3 ? qw[z][3] : lag == 2 ? qw[z][2] : qw[z][1]) * x;
        sh[(2 * t + (i >= dk)) * dk + i % dk] = st_silu(y);
#pragma unroll
        for (int q = 0; q < ST_MAX_TAPS - 1; q++) sq[q] = q == lag - 1 ? x : q + 1 < ST_MAX_TAPS - 1 ? sq[q + 1] : 0.f;
      }
      if (!a.save)
#pragma unroll
        for (int q = 0; q < ST_MAX_TAPS - 1; q++)
          if (q < lag) a.conv[c * lag + q] = sq[q];
    }
  }
  __syncthreads();
  const float invSqrt = rsqrtf((float)dk);
  const int saved = a.Hk * dk + a.Hv * dv + a.Hv;
  for (int g0 = 0; g0 < G; g0 += per) {
    const int g = g0 + tid / dv;
    const bool on = tid / dv < per && g < G;
    const int h = ST_HEAD(g);
    const int c = 2 * a.Hk * dk + h * dv + j;
    const long long sbase = (long long)h * dk * dv + j;
    if (on && !one) {
#pragma unroll
      for ST_DIMS(i) s[i] = a.rec[sbase + (long long)i * dv];
#pragma unroll
      for (int q = 0; q < ST_MAX_TAPS; q++) w[q] = q < a.taps ? a.convW[c * a.taps + q] : 0.f;
#pragma unroll
      for (int q = 0; q < ST_MAX_TAPS - 1; q++) st[q] = q < lag ? a.conv[c * lag + q] : 0.f;
      dtb = a.dtBias[h];
      nega = a.negA[h];
      nw = a.norm[j];
    }
    for (int t = 0; t < T; t++) {
      const bf16 *row = a.p + (long long)t * a.cols;
      const float *qs = sh + 2 * t * dk, *ks = qs + dk;
      float o = 0.f, z = 0.f;
      if (on) {
        const float x = st_f(row[c]);
        const float bv = st_f(row[C + a.Hv * dv + h]), av = st_f(row[C + a.Hv * dv + a.Hv + h]);
        z = st_f(row[C + h * dv + j]);
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < ST_MAX_TAPS - 1; q++)
          if (q < lag) v += w[q] * st[q];
        v = st_silu(v + w[lag] * x);
#pragma unroll
        for (int q = 0; q < ST_MAX_TAPS - 2; q++) st[q] = q + 1 < lag ? st[q + 1] : st[q];
        if (lag > 0) st[lag - 1] = x;
        float qq = 0.f, kk = 0.f;
#pragma unroll
        for ST_DIMS(i) {
          qq += qs[i] * qs[i];
          kk += ks[i] * ks[i];
        }
        const float qscale = invSqrt * rsqrtf(qq + 1e-6f), kscale = rsqrtf(kk + 1e-6f);
        const float u = av + dtb;
        const float sp = u > 20.f ? u : log1pf(expf(u));
        const float decay = expf(nega * sp), beta = st_sigmoid(bv);
        float mem = 0.f;
#pragma unroll
        for ST_DIMS(i) {
          s[i] *= decay;
          mem += s[i] * ks[i];
        }
        const float delta = (v - mem * kscale) * beta;
#pragma unroll
        for ST_DIMS(i) {
          s[i] += ks[i] * kscale * delta;
          o += s[i] * qs[i];
        }
        o *= qscale;
        if (a.save) {
          float *sv = a.save + (long long)t * saved;
          if (g == 0)
            for (int i = j; i < dk; i += dv) sv[kh * dk + i] = ks[i] * kscale;
          sv[a.Hk * dk + h * dv + j] = delta;
          if (j == 0) sv[a.Hk * dk + a.Hv * dv + h] = decay;
        }
      }
      // The gated RMSNorm of the head's output. dv is a multiple of 32 and a
      // warp lies within one head, or (tests) the head's threads are part of
      // a warp: the sum goes through shared memory by head then.
      float sum = 0.f;
      if (dv >= 32) {
        const float ws = st_wsum(on ? o * o : 0.f);
        if ((tid & 31) == 0) red[tid >> 5] = ws;
        __syncthreads();
        const int w0 = (tid / dv) * (dv >> 5);
        for (int q = 0; q < (dv >> 5); q++) sum += red[w0 + q];
        __syncthreads();
      } else {
#pragma unroll
        for (int q = 0; q < 32; q++) {
          const float u = __shfl_sync(0xffffffffu, on ? o * o : 0.f, q);
          const int other = (tid & ~31) + q;
          if (other / dv == tid / dv) sum += u;
        }
      }
      if (on) {
        const float y = o * rsqrtf(sum / (float)dv + a.eps) * nw;
        a.out[(long long)t * a.Hv * dv + h * dv + j] = st_b(y * (a.silu ? st_silu(z) : st_sigmoid(z)));
      }
    }
    if (on && !a.save) {
#pragma unroll
      for ST_DIMS(i) a.rec[sbase + (long long)i * dv] = s[i];
#pragma unroll
      for (int q = 0; q < ST_MAX_TAPS - 1; q++)
        if (q < lag) a.conv[c * lag + q] = st[q];
    }
  }
}
// The states of every layer after the first n[0] tokens of a window that ran
// with save: grid (value heads, layers) for the delta rule, dv threads.
extern "C" __global__ void step_delta_commit(const StDelta *layers, const long long *n) {
  STEP_NEXT();
  STEP_WAIT();
  const StDelta a = layers[blockIdx.y];
  const int h = blockIdx.x, j = threadIdx.x, kept = (int)n[0];
  if (j >= a.dv || h >= a.Hv || kept <= 0) return;
  const int kh = a.tiled ? h % a.Hk : h / (a.Hv / a.Hk);
  const int saved = a.Hk * a.dk + a.Hv * a.dv + a.Hv;
  float decay[8], delta[8];
  for (int t = 0; t < kept; t++) {
    const float *sv = a.save + (long long)t * saved;
    delta[t] = sv[a.Hk * a.dk + h * a.dv + j];
    decay[t] = sv[a.Hk * a.dk + a.Hv * a.dv + h];
  }
  float *s = a.rec + (long long)h * a.dk * a.dv + j;
#pragma unroll 8
  for (int i = 0; i < a.dk; i++) {
    float v = s[(long long)i * a.dv];
    for (int t = 0; t < kept; t++) v = v * decay[t] + a.save[(long long)t * saved + kh * a.dk + i] * delta[t];
    s[(long long)i * a.dv] = v;
  }
}

// The same for the short convolutions: grid (channels / 256, layers).
extern "C" __global__ void step_conv_commit(const StDelta *layers, const long long *n) {
  STEP_NEXT();
  STEP_WAIT();
  const StDelta a = layers[blockIdx.y];
  const int C = 2 * a.Hk * a.dk + a.Hv * a.dv, lag = a.taps - 1, kept = (int)n[0];
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C || kept <= 0) return;
  float st[ST_MAX_TAPS - 1];
  for (int j = 0; j < lag; j++) {
    const int from = j + kept; // of the lag old inputs and the tokens after them
    st[j] = from < lag ? a.conv[c * lag + from] : st_f(a.p[(long long)(from - lag) * a.cols + c]);
  }
  for (int j = 0; j < lag; j++) a.conv[c * lag + j] = st[j];
}

// ---------------------------------------------------------------------------
// Gated full attention. p (T, cols): q (NH heads of query and gate, or query
// alone), k (KH), v (KH), and Qwen4's indexer (IH queries and one key of IDim).
struct StAttn {
  const bf16 *p;
  const long long *pos; // (T)
  const bf16 *qNorm, *kNorm, *iqNorm, *ikNorm;
  bf16 *q;         // (T, NH, HD)
  bf16 *K, *V;     // the cache (KH, Cap, HD)
  float *iq;       // (T, IH, IDim)
  bf16 *raw;       // the indexer's keys by token (Cap, IDim)
  float *keys;     // and by block (Cap / ratio, IDim)
  float *score;    // (T, nKeys)
  int *pick;       // (T, budget + 1) blocks, ascending; the last the unfinished one
  int *len;        // (T) keys a query attends to
  float *part;     // (T, NH, splits, HD + 2)
  bf16 *out;       // (T, NH * HD)
  int T, cols, NH, KH, HD, Cap, rot, gated, splits;
  int IH, IDim, ratio, budget, nKeys; // budget in blocks; IH 0: no indexer
  float base, eps, scale;
};

// x (n values in v, one a thread per stride) as RMSNorm and rotary embedding
// leave it, both rounded to BF16, in the shared row.
__device__ __forceinline__ void st_norm_rope(float *row, const bf16 *w, int n, int rot, float base, float eps, long long pos,
                                             float *red) {
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += row[i] * row[i];
  const float r = rsqrtf(st_bsum(ss, red) / (float)n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) row[i] = st_r(row[i] * r * st_f(w[i]));
  __syncthreads();
  const int half = rot / 2;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float theta = (float)pos * powf(base, -(float)(2 * i) / (float)rot);
    const float c = cosf(theta), s = sinf(theta), a = row[i], b = row[i + half];
    row[i] = st_r(a * c - b * s);
    row[i + half] = st_r(a * s + b * c);
  }
  __syncthreads();
}

// Grid (NH + KH + IH + 1, T), 128 threads: a query head; a key / value head,
// written to the cache at its position; an indexer query; the indexer key,
// and the key of its block when the token completes it.
extern "C" __global__ void step_attn_prep(StAttn a) {
  __shared__ float red[32];
  __shared__ float row[512];
  STEP_NEXT();
  STEP_WAIT();
  const int t = blockIdx.y, tid = threadIdx.x, HD = a.HD;
  int u = blockIdx.x;
  const bf16 *p = a.p + (long long)t * a.cols;
  const long long pos = a.pos[t];
  const int qw = a.gated ? 2 * HD : HD, kOff = a.NH * qw, vOff = kOff + a.KH * HD, iOff = vOff + a.KH * HD;
  if (u < a.NH) {
    for (int i = tid; i < HD; i += blockDim.x) row[i] = st_f(p[u * qw + i]);
    __syncthreads();
    st_norm_rope(row, a.qNorm, HD, a.rot, a.base, a.eps, pos, red);
    bf16 *o = a.q + ((long long)t * a.NH + u) * HD;
    for (int i = tid; i < HD; i += blockDim.x) o[i] = st_b(row[i]);
    return;
  }
  u -= a.NH;
  if (u < a.KH) {
    for (int i = tid; i < HD; i += blockDim.x) row[i] = st_f(p[kOff + u * HD + i]);
    __syncthreads();
    st_norm_rope(row, a.kNorm, HD, a.rot, a.base, a.eps, pos, red);
    const long long at = ((long long)u * a.Cap + pos) * HD;
    for (int i = tid; i < HD; i += blockDim.x) {
      a.K[at + i] = st_b(row[i]);
      a.V[at + i] = p[vOff + u * HD + i];
    }
    return;
  }
  u -= a.KH;
  if (a.IH == 0) return;
  const int D = a.IDim;
  if (u < a.IH) {
    for (int i = tid; i < D; i += blockDim.x) row[i] = st_f(p[iOff + u * D + i]);
    __syncthreads();
    st_norm_rope(row, a.iqNorm, D, a.rot, a.base, a.eps, pos, red);
    float *o = a.iq + ((long long)t * a.IH + u) * D;
    for (int i = tid; i < D; i += blockDim.x) o[i] = row[i];
    return;
  }
  const int kAt = iOff + a.IH * D;
  for (int i = tid; i < D; i += blockDim.x) a.raw[pos * D + i] = p[kAt + i];
  if ((pos + 1) % a.ratio != 0) return;
  const long long start = pos + 1 - a.ratio;
  for (int i = tid; i < D; i += blockDim.x) {
    float s = 0.f;
    for (int r = 0; r < a.ratio; r++) {
      const long long at = start + r, back = pos - at; // the window's own tokens are not in raw for sure yet
      s += st_f(back <= t ? a.p[(long long)(t - back) * a.cols + kAt + i] : a.raw[at * D + i]);
    }
    row[i] = st_r(s * (1.0f / (float)a.ratio));
  }
  __syncthreads();
  st_norm_rope(row, a.ikNorm, D, a.rot, a.base, a.eps, start, red);
  float *o = a.keys + start / a.ratio * D;
  for (int i = tid; i < D; i += blockDim.x) o[i] = row[i];
}

#define ST_SCORE_KEYS 64 // keys a block of step_index_score
// The indexer's score of each complete block, once there are more than the
// budget: the sum over its heads of relu(q . key). Grid (nKeys / 64, T), 256
// threads: a warp a key, 8 keys a warp. IH <= 8, IDim a multiple of 4.
extern "C" __global__ void step_index_score(StAttn a) {
  __shared__ float qs[8 * 128];
  STEP_NEXT();
  STEP_WAIT();
  const int t = blockIdx.y, D = a.IDim, H = a.IH;
  const int n = (int)((a.pos[t] + 1) / a.ratio);
  const int k0 = blockIdx.x * ST_SCORE_KEYS;
  if (n <= a.budget || k0 >= n) return;
  const float *q = a.iq + (long long)t * H * D;
  for (int i = threadIdx.x; i < H * D; i += blockDim.x) qs[i] = q[i];
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  for (int k = k0 + warp; k < k0 + ST_SCORE_KEYS && k < n; k += nw) {
    float acc[8];
#pragma unroll
    for (int h = 0; h < 8; h++) acc[h] = 0.f;
    const float4 *row = reinterpret_cast<const float4 *>(a.keys + (long long)k * D);
    for (int i = lane; i < D / 4; i += 32) {
      const float4 v = row[i];
#pragma unroll
      for (int h = 0; h < 8; h++)
        if (h < H) {
          const float4 x = *reinterpret_cast<const float4 *>(qs + h * D + 4 * i);
          acc[h] += v.x * x.x + v.y * x.y + v.z * x.z + v.w * x.w;
        }
    }
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < 8; h++)
      if (h < H) s += fmaxf(st_wsum(acc[h]), 0.f);
    if (lane == 0) a.score[(long long)t * a.nKeys + k] = s;
  }
}

// Exclusive prefix sums of v over the block's threads (all gets the total);
// tmp holds an int per warp.
__device__ __forceinline__ int st_scan(int v, int *tmp, int *all) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int s = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, s, o);
    if (lane >= o) s += u;
  }
  if (lane == 31) tmp[warp] = s;
  __syncthreads();
  int before = 0, total = 0;
  for (int w = 0; w < nw; w++) {
    if (w < warp) before += tmp[w];
    total += tmp[w];
  }
  __syncthreads();
  *all = total;
  return before + s - v;
}

// The blocks each query attends to: one block a token, 256 threads. Up to the
// budget every complete block; past it the budget's best by score, the earlier
// of equal ones. The threshold comes from four passes of an 8-bit histogram
// over the scores' bits (none is negative).
extern "C" __global__ void step_index_pick(StAttn a) {
  __shared__ int hist[256];
  __shared__ int tmp[32];
  __shared__ int found;
  STEP_NEXT();
  STEP_WAIT();
  const int t = blockIdx.x, tid = threadIdx.x, bs = blockDim.x;
  const long long p1 = a.pos[t] + 1;
  const int n = (int)(p1 / a.ratio), tail = (int)(p1 % a.ratio), k = min(n, a.budget);
  int *pick = a.pick + (long long)t * (a.budget + 1);
  if (tid == 0) a.len[t] = k * a.ratio + tail;
  if (n <= a.budget) {
    for (int i = tid; i <= k && i < a.budget + 1; i += bs) pick[i] = i; // the entry after the last: the unfinished block
    return;
  }
  const unsigned *s = reinterpret_cast<const unsigned *>(a.score + (long long)t * a.nKeys);
  unsigned prefix = 0;
  int want = k; // how many of the elements that share the prefix are in
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += bs) hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += bs) {
      const unsigned v = s[i];
      if (shift == 24 || (v >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&hist[(v >> shift) & 255], 1);
    }
    __syncthreads();
    // The highest bin at which the count from the top reaches want.
    int total, above;
    const int c = hist[255 - tid];
    above = st_scan(c, tmp, &total);
    if (above < want && above + c >= want) found = 255 - tid;
    __syncthreads();
    const int bin = found;
    const int down = 255 - bin; // the thread that found it
    if (tid == down) tmp[0] = above;
    __syncthreads();
    want -= tmp[0];
    prefix |= (unsigned)bin << shift;
    __syncthreads();
  }
  // Elements above the threshold are in, and the first want of those at it.
  const int per = (n + bs - 1) / bs, lo = min(n, tid * per), hi = min(n, lo + per);
  int gt = 0, eq = 0, all;
  for (int i = lo; i < hi; i++) {
    gt += s[i] > prefix;
    eq += s[i] == prefix;
  }
  const int gt0 = st_scan(gt, tmp, &all), eq0 = st_scan(eq, tmp, &all);
  int g = gt0, e = eq0;
  for (int i = lo; i < hi; i++) {
    if (s[i] > prefix) {
      pick[g + min(e, want)] = i;
      g++;
    } else if (s[i] == prefix) {
      if (e < want) pick[g + e] = i;
      e++;
    }
  }
  if (tid == 0) pick[k] = n;
}

// Attention over the cache, the keys in splits of ST_KEYS: grid (KH * T,
// splits), 256 threads; block (t, kh, s) serves the g = NH / KH query heads of
// its KV head. A warp a key for the scores, then a warp a head for the softmax
// of the split, then p . V. part per head and split: the largest score, the
// sum of exp, the D sums. Shared: g rows of D and of ST_KEYS floats, and 2 g D
// for the two halves of the keys.
#define ST_KEYS 64
#define ST_MAX_G 16
extern "C" __global__ void step_attn_partial(StAttn a) {
  extern __shared__ __align__(16) float sm[];
  __shared__ int rowOf[ST_KEYS];
  STEP_NEXT();
  STEP_WAIT();
  const int t = blockIdx.x / a.KH, kh = blockIdx.x % a.KH, s = blockIdx.y, D = a.HD, g = a.NH / a.KH;
  const int n = a.IH ? a.len[t] : (int)a.pos[t] + 1;
  const int j0 = s * ST_KEYS;
  if (j0 >= n) return;
  const int cnt = min(ST_KEYS, n - j0);
  const int *pick = a.pick + (long long)t * (a.budget + 1);
  float *q = sm, *pr = sm + g * D, *half = pr + g * ST_KEYS;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  const bf16 *qsrc = a.q + ((long long)t * a.NH + kh * g) * D;
  for (int i = tid; i < g * D; i += blockDim.x) q[i] = st_f(qsrc[i]);
  __syncthreads();
  const bf16 *Kb = a.K + (long long)kh * a.Cap * D, *Vb = a.V + (long long)kh * a.Cap * D;
  for (int j = tid; j < cnt; j += blockDim.x) {
    const int at = j0 + j;
    rowOf[j] = a.IH ? pick[at / a.ratio] * a.ratio + at % a.ratio : at;
  }
  __syncthreads();
  // A lane takes 8 dims of a key (D <= 256), all the warp's keys in flight.
  const bool on = lane < D / 8;
  uint4 kr[ST_KEYS / 8];
#pragma unroll
  for (int c = 0; c < ST_KEYS / 8; c++) {
    const int j = warp + 8 * c;
    if (on && j < cnt) kr[c] = reinterpret_cast<const uint4 *>(Kb + (long long)rowOf[j] * D)[lane];
  }
#pragma unroll
  for (int c = 0; c < ST_KEYS / 8; c++) {
    const int j = warp + 8 * c;
    if (j < cnt) {
      float f[8];
      if (on) st_un8(kr[c], f);
#pragma unroll
      for (int h = 0; h < ST_MAX_G; h++) {
        if (h < g) {
          float v = 0.f;
          if (on) {
            const float4 *x = reinterpret_cast<const float4 *>(q + h * D + 8 * lane);
            const float4 x0 = x[0], x1 = x[1];
            v = f[0] * x0.x + f[1] * x0.y + f[2] * x0.z + f[3] * x0.w + f[4] * x1.x + f[5] * x1.y + f[6] * x1.z + f[7] * x1.w;
          }
          v = st_wsum(v);
          if (lane == 0) pr[h * ST_KEYS + j] = v * a.scale;
        }
      }
    }
  }
  __syncthreads();
  for (int h = warp; h < g; h += nw) {
    float m = -INFINITY, v[2];
#pragma unroll
    for (int c = 0; c < 2; c++) {
      v[c] = lane + 32 * c < cnt ? pr[h * ST_KEYS + lane + 32 * c] : -INFINITY;
      m = fmaxf(m, v[c]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.f;
#pragma unroll
    for (int c = 0; c < 2; c++) {
      if (lane + 32 * c < cnt) {
        const float e = expf(v[c] - m);
        pr[h * ST_KEYS + lane + 32 * c] = e;
        l += e;
      }
    }
    l = st_wsum(l);
    if (lane == 0) {
      float *o = a.part + (((long long)t * a.NH + kh * g + h) * a.splits + s) * (D + 2);
      o[0] = m;
      o[1] = l;
    }
  }
  __syncthreads();
  // p . V: each half of the threads takes every other key, two dims a thread.
  const int hb = blockDim.x / 2, side = tid / hb, u = tid % hb;
  for (int d = u; d < D / 2; d += hb) {
    float acc[ST_MAX_G][2];
#pragma unroll
    for (int h = 0; h < ST_MAX_G; h++) acc[h][0] = acc[h][1] = 0.f;
#pragma unroll 16
    for (int j = side; j < cnt; j += 2) {
      const unsigned vv = reinterpret_cast<const unsigned *>(Vb + (long long)rowOf[j] * D)[d];
      const float v0 = __uint_as_float(vv << 16), v1 = __uint_as_float(vv & 0xffff0000u);
#pragma unroll
      for (int h = 0; h < ST_MAX_G; h++) {
        if (h < g) {
          const float w = pr[h * ST_KEYS + j];
          acc[h][0] += w * v0;
          acc[h][1] += w * v1;
        }
      }
    }
#pragma unroll
    for (int h = 0; h < ST_MAX_G; h++) {
      if (h < g) {
        half[(side * g + h) * D + 2 * d] = acc[h][0];
        half[(side * g + h) * D + 2 * d + 1] = acc[h][1];
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < g * D; i += blockDim.x) {
    const int h = i / D, d = i % D;
    a.part[(((long long)t * a.NH + kh * g + h) * a.splits + s) * (D + 2) + 2 + d] = half[i] + half[g * D + i];
  }
}

// The splits of a head together, times its output gate: grid (NH, T), 256
// threads. out (T, NH * HD).
extern "C" __global__ void step_attn_combine(StAttn a) {
  extern __shared__ float w[]; // a weight per split
  STEP_NEXT();
  STEP_WAIT();
  const int h = blockIdx.x, t = blockIdx.y, D = a.HD, tid = threadIdx.x;
  const int n = a.IH ? a.len[t] : (int)a.pos[t] + 1, ns = (n + ST_KEYS - 1) / ST_KEYS;
  const float *pp = a.part + ((long long)t * a.NH + h) * a.splits * (D + 2);
  for (int s = tid; s < ns; s += blockDim.x) w[s] = pp[(long long)s * (D + 2)];
  __syncthreads();
  float m = -INFINITY;
  for (int s = 0; s < ns; s++) m = fmaxf(m, w[s]);
  __syncthreads();
  for (int s = tid; s < ns; s += blockDim.x) w[a.splits + s] = expf(w[s] - m);
  __syncthreads();
  for (int s = tid; s < ns; s += blockDim.x) w[s] = w[a.splits + s] * pp[(long long)s * (D + 2) + 1];
  __syncthreads();
  float l = 0.f;
  for (int s = 0; s < ns; s++) l += w[s];
  const bf16 *gate = a.p + (long long)t * a.cols + h * 2 * D + D;
  for (int d = tid; d < D; d += blockDim.x) {
    float v = 0.f;
#pragma unroll 16
    for (int s = 0; s < ns; s++) v += w[a.splits + s] * pp[(long long)s * (D + 2) + 2 + d];
    v = st_r(v / l);
    if (a.gated) v *= st_r(st_sigmoid(st_f(gate[d])));
    a.out[((long long)t * a.NH + h) * D + d] = st_b(v);
  }
}

// ---------------------------------------------------------------------------
// The feed-forward part: routed NVFP4 experts (nvfp4.cu has the format) and
// the gated shared expert.
struct StMoE {
  const bf16 *x;  // (T, H)
  const bf16 *p;  // (T, E + 2 Is + 1): the router's logits, the shared
                  // expert's gate and up rows, and its gate's logit
  int *ids;       // (T, topk)
  float *w;       // (T, topk)
  bf16 *hs;       // (T, Is): the shared expert's gated rows
  float *sg;      // (T)
  bf16 *h;        // (T * topk, I)
  bf16 *out;      // (T, H)
  const uint4 *guCodes; // (E, 2 I, H / 2 bytes)
  const unsigned short *guScales;
  const float *guRow;
  const uint2 *dnCodes; // (E, H, I / 2 bytes)
  const unsigned char *dnScales;
  const float *dnRow;
  const void *sdown; // (H, Is), BF16 or int8
  const float *sdownScale;
  int T, H, I, Is, E, topk, norm, sdownI8;
};

// Softmax over the experts, the topk (the earlier of equal ones) and their
// weights, and the shared expert's activation. A block a token, 256 threads.
extern "C" __global__ void step_route(StMoE a) {
  __shared__ float red[32];
  __shared__ float best[8];
  __shared__ int at[8];
  STEP_NEXT();
  STEP_WAIT();
  const int t = blockIdx.x, tid = threadIdx.x, bs = blockDim.x, E = a.E;
  const bf16 *p = a.p + (long long)t * (E + 2 * a.Is + 1);
  for (int i = tid; i < a.Is; i += bs) {
    const float g = st_f(p[E + i]), u = st_f(p[E + a.Is + i]);
    a.hs[(long long)t * a.Is + i] = st_b(st_r(st_silu(g)) * u);
  }
  if (tid == 0) a.sg[t] = st_r(st_sigmoid(st_f(p[E + 2 * a.Is])));
  // At most 4 experts a thread (E <= 1024).
  float v[4];
  float m = -INFINITY;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    v[c] = tid + c * bs < E ? st_f(p[tid + c * bs]) : -INFINITY;
    m = fmaxf(m, v[c]);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((tid & 31) == 0) red[tid >> 5] = m;
  __syncthreads();
  for (int i = 0; i < (bs >> 5); i++) m = fmaxf(m, red[i]);
  __syncthreads();
  float l = 0.f;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    v[c] = tid + c * bs < E ? expf(v[c] - m) : -1.f;
    l += tid + c * bs < E ? v[c] : 0.f;
  }
  l = st_bsum(l, red);
#pragma unroll
  for (int c = 0; c < 4; c++)
    if (v[c] >= 0.f) v[c] /= l;
  float sum = 0.f;
  for (int k = 0; k < a.topk; k++) {
    float b = -2.f;
    int id = 1 << 30;
#pragma unroll
    for (int c = 0; c < 4; c++)
      if (v[c] > b) {
        b = v[c];
        id = tid + c * bs;
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float b2 = __shfl_xor_sync(0xffffffffu, b, o);
      const int i2 = __shfl_xor_sync(0xffffffffu, id, o);
      if (b2 > b || (b2 == b && i2 < id)) {
        b = b2;
        id = i2;
      }
    }
    if ((tid & 31) == 0) {
      best[tid >> 5] = b;
      at[tid >> 5] = id;
    }
    __syncthreads();
    for (int i = 0; i < (bs >> 5); i++)
      if (best[i] > b || (best[i] == b && at[i] < id)) {
        b = best[i];
        id = at[i];
      }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 4; c++)
      if (tid + c * bs == id) v[c] = -1.f;
    sum += b;
    if (tid == 0) {
      a.ids[t * a.topk + k] = id;
      a.w[t * a.topk + k] = b;
    }
  }
  __syncthreads();
  if (a.norm && tid == 0)
    for (int k = 0; k < a.topk; k++) a.w[t * a.topk + k] /= sum;
}

// A dense MLP's gated rows, silu(gate) * up: p (T, 2 I), hs (T, I). 256
// threads a block.
extern "C" __global__ void step_swiglu(const bf16 *p, bf16 *hs, int I, int T) {
  STEP_NEXT();
  STEP_WAIT();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, t = i / I, n = i % I;
  if (t < T) hs[i] = st_b(st_r(st_silu(st_f(p[(long long)t * 2 * I + n]))) * st_f(p[(long long)t * 2 * I + I + n]));
}

__device__ __forceinline__ float st_e2m1(int c) {
  const int ex = (c >> 1) & 3, m = c & 1;
  const float v = ex == 0 ? 0.5f * m : (1.f + 0.5f * m) * (float)(1 << (ex - 1));
  return (c & 8) ? -v : v;
}
__device__ __forceinline__ float st_ue4m3(unsigned int b) {
  return __half2float(__ushort_as_half((unsigned short)((b & 0x7Fu) << 7))) * 256.0f;
}

// Both values of every code byte, in shared memory.
__device__ __forceinline__ void st_lut(float2 *lut) {
  for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = make_float2(st_e2m1(i & 15), st_e2m1(i >> 4));
}

__device__ __forceinline__ float st_dot8(unsigned c, const float2 *lut, const float *x) {
  const float2 a = lut[c & 255], b = lut[(c >> 8) & 255], d = lut[(c >> 16) & 255], e = lut[c >> 24];
  return a.x * x[0] + a.y * x[1] + b.x * x[2] + b.y * x[3] + d.x * x[4] + d.y * x[5] + e.x * x[6] + e.y * x[7];
}

// h[pair, n] = silu(gate row n) * up row n: grid (I / 32, T * topk), 256
// threads, 4 + 4 rows a warp; a lane takes 32 values (16 bytes of codes, two
// scales) at a time. H a multiple of 32.
extern "C" __global__ void __launch_bounds__(256) step_moe_up(StMoE a) {
  __shared__ float2 lut[256];
  st_lut(lut);
  __syncthreads();
  STEP_NEXT();
  STEP_WAIT();
  const int pair = blockIdx.y, t = pair / a.topk, lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4, I = a.I, nc = a.H / 32;
  if (n0 >= I) return;
  const long long e = a.ids[pair], base = e * 2 * I + n0;
  float g[4], u[4], gr[4], ur[4];
#pragma unroll
  for (int r = 0; r < 4; r++) {
    g[r] = u[r] = 0.f;
    if (n0 + r < I) {
      gr[r] = __ldg(a.guRow + base + r);
      ur[r] = __ldg(a.guRow + base + I + r);
    }
  }
  for (int c = lane; c < nc; c += 32) {
    uint4 w[8], xr[4];
    unsigned short sc[8];
    const uint4 *xp = reinterpret_cast<const uint4 *>(a.x + (long long)t * a.H + 32 * c);
#pragma unroll
    for (int q = 0; q < 4; q++) xr[q] = xp[q];
#pragma unroll
    for (int r = 0; r < 8; r++) {
      const long long at = (base + (r & 3) + (r >> 2) * (long long)I) * nc + c;
      if (n0 + (r & 3) < I) {
        w[r] = __ldg(a.guCodes + at);
        sc[r] = __ldg(a.guScales + at);
      }
    }
    float xv[32];
#pragma unroll
    for (int q = 0; q < 4; q++) st_un8(xr[q], xv + 8 * q);
#pragma unroll
    for (int r = 0; r < 8; r++) {
      if (n0 + (r & 3) < I) {
        const float d = (st_dot8(w[r].x, lut, xv) + st_dot8(w[r].y, lut, xv + 8)) * st_ue4m3(sc[r] & 255) +
                        (st_dot8(w[r].z, lut, xv + 16) + st_dot8(w[r].w, lut, xv + 24)) * st_ue4m3(sc[r] >> 8);
        if (r < 4) g[r] += d;
        else u[r - 4] += d;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const float gs = st_wsum(g[r]), us = st_wsum(u[r]);
    if (lane == 0 && n0 + r < I) {
      const float gv = st_r(gs * gr[r]), uv = st_r(us * ur[r]);
      a.h[(long long)pair * I + n0 + r] = st_b(st_r(st_silu(gv)) * uv);
    }
  }
}

// out[t, n] = sum over the token's experts of weight * (down row n . h), plus
// the shared expert's row times its gate: grid (H / 16, T), 256 threads, 2
// rows a warp; a lane takes 16 values of a row.
#define ST_MOE_K 8 // experts whose rows are in flight together
extern "C" __global__ void __launch_bounds__(256) step_moe_down(StMoE a) {
  __shared__ float2 lut[256];
  st_lut(lut);
  __syncthreads();
  const int t = blockIdx.y, lane = threadIdx.x & 31, I = a.I, nc = I / 16;
  const int n0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
  const int sc0 = a.sdownI8 ? a.Is / 16 : a.Is / 8;
  const uint4 *sd = reinterpret_cast<const uint4 *>(a.sdown);
  uint4 first[2];
#pragma unroll
  for (int r = 0; r < 2; r++)
    if (n0 < a.H && lane < sc0) first[r] = __ldg(sd + (long long)(n0 + r) * sc0 + lane);
  STEP_NEXT();
  STEP_WAIT();
  if (n0 >= a.H) return;
  // What the whole token needs, and the first rows' pieces, all in flight at
  // once. H is a multiple of 2.
  const bf16 *hs = a.hs + (long long)t * a.Is;
  const float sg = a.sg[t];
  float ss[2];
#pragma unroll
  for (int r = 0; r < 2; r++) ss[r] = a.sdownI8 ? a.sdownScale[n0 + r] : 1.f;
  int ids[ST_MOE_K];
  float wt[ST_MOE_K];
  uint4 hv[ST_MOE_K][2];
#pragma unroll
  for (int k = 0; k < ST_MOE_K; k++)
    if (k < a.topk) {
      ids[k] = a.ids[t * a.topk + k];
      wt[k] = a.w[t * a.topk + k];
    }
  float acc[2] = {0.f, 0.f};
  for (int c = lane; c < sc0; c += 32) {
    float xv[16];
    if (a.sdownI8) StFmt<1>::act(hs + 16 * c, xv);
    else StFmt<0>::act(hs + 8 * c, xv);
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const uint4 w = c == lane ? first[r] : __ldg(sd + (long long)(n0 + r) * sc0 + c);
      acc[r] += a.sdownI8 ? StFmt<1>::dot(w, xv) : StFmt<0>::dot(w, xv);
    }
  }
  float tot[2] = {0.f, 0.f};
  for (int k0 = 0; k0 < a.topk; k0 += ST_MOE_K) {
    float row[ST_MOE_K][2], ac[ST_MOE_K][2];
    long long base[ST_MOE_K];
#pragma unroll
    for (int k = 0; k < ST_MOE_K; k++)
      if (k0 + k < a.topk) {
        if (k0 > 0) {
          ids[k] = a.ids[t * a.topk + k0 + k];
          wt[k] = a.w[t * a.topk + k0 + k];
        }
        base[k] = (long long)ids[k] * a.H + n0;
#pragma unroll
        for (int r = 0; r < 2; r++) {
          row[k][r] = __ldg(a.dnRow + base[k] + r);
          ac[k][r] = 0.f;
        }
      }
    for (int c = lane; c < nc; c += 32) {
      uint2 cw[ST_MOE_K][2];
      unsigned char sc[ST_MOE_K][2];
#pragma unroll
      for (int k = 0; k < ST_MOE_K; k++)
        if (k0 + k < a.topk) {
          const uint4 *hp = reinterpret_cast<const uint4 *>(a.h + (long long)(t * a.topk + k0 + k) * I + 16 * c);
          hv[k][0] = hp[0];
          hv[k][1] = hp[1];
#pragma unroll
          for (int r = 0; r < 2; r++) {
            cw[k][r] = __ldg(a.dnCodes + (base[k] + r) * nc + c);
            sc[k][r] = __ldg(a.dnScales + (base[k] + r) * nc + c);
          }
        }
#pragma unroll
      for (int k = 0; k < ST_MOE_K; k++)
        if (k0 + k < a.topk) {
          float xv[16];
          st_un8(hv[k][0], xv);
          st_un8(hv[k][1], xv + 8);
#pragma unroll
          for (int r = 0; r < 2; r++)
            ac[k][r] += (st_dot8(cw[k][r].x, lut, xv) + st_dot8(cw[k][r].y, lut, xv + 8)) * st_ue4m3(sc[k][r]);
        }
    }
#pragma unroll
    for (int k = 0; k < ST_MOE_K; k++)
      if (k0 + k < a.topk) {
#pragma unroll
        for (int r = 0; r < 2; r++) tot[r] += ac[k][r] * row[k][r] * wt[k];
      }
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const float v = st_wsum(tot[r]), u = st_wsum(acc[r]);
    if (lane == 0) a.out[(long long)t * a.H + n0 + r] = st_b(st_r(v) + st_r(st_r(u * ss[r]) * sg));
  }
}

// ---------------------------------------------------------------------------
// Qwen4's per-layer embedding (models/qwen4.go perLayerEmbedding), after its
// n-gram rows (ngram_embed) and their key and value projections p (T, S D + D).
struct StPLE {
  const bf16 *p;
  float *h;                                  // (T, S D), the result added in place
  const float *nKey, *nQuery, *nConv;        // (S, D)
  float *v, *in;                             // (T, S D)
  const float *taps[4];                      // (S D) each, oldest first
  float *state;                              // (held, S D), the inputs before these tokens
  int T, S, D, ntaps, skip, held, advance;   // advance: the state takes the tokens in
  float eps;
};

// A block a token and stream, 256 threads: the value gated by how well the
// stream matches the key, and its norm (the convolution's input).
extern "C" __global__ void step_ple_gate(StPLE a) {
  __shared__ float red[32];
  STEP_NEXT();
  STEP_WAIT();
  const int b = blockIdx.x, t = b / a.S, s = b % a.S, D = a.D, tid = threadIdx.x;
  const bf16 *p = a.p + (long long)t * (a.S + 1) * D;
  const float *h = a.h + (long long)b * D;
  const float *wk = a.nKey + s * D, *wq = a.nQuery + s * D, *wc = a.nConv + s * D;
  float kk = 0.f, qq = 0.f;
  for (int d = tid; d < D; d += blockDim.x) {
    const float k = st_f(p[s * D + d]), q = h[d];
    kk += k * k;
    qq += q * q;
  }
  const float kr = rsqrtf(st_bsum(kk, red) / (float)D + a.eps), qr = rsqrtf(st_bsum(qq, red) / (float)D + a.eps);
  float g = 0.f;
  for (int d = tid; d < D; d += blockDim.x) g += (st_f(p[s * D + d]) * kr * wk[d]) * (h[d] * qr * wq[d]);
  g = st_bsum(g, red) * rsqrtf((float)D);
  const float m = sqrtf(fmaxf(fabsf(g), 1e-6f));
  const float gate = st_sigmoid(g > 0.f ? m : g < 0.f ? -m : 0.f);
  float vv = 0.f;
  for (int d = tid; d < D; d += blockDim.x) {
    const float v = gate * st_f(p[a.S * D + d]);
    a.v[(long long)b * D + d] = v;
    vv += v * v;
  }
  const float vr = rsqrtf(st_bsum(vv, red) / (float)D + a.eps);
  for (int d = tid; d < D; d += blockDim.x) a.in[(long long)b * D + d] = gate * st_f(p[a.S * D + d]) * vr * wc[d];
}

// The dilated causal convolution, its SiLU, and the sum onto the streams; a
// thread a channel, all tokens.
#define ST_MAX_HELD 16
extern "C" __global__ void step_ple_conv(StPLE a) {
  STEP_NEXT();
  STEP_WAIT();
  const int W = a.S * a.D, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= W) return;
  for (int t = 0; t < a.T; t++) {
    float sum = 0.f;
    for (int j = 0; j < a.ntaps; j++) {
      const int at = j * a.skip + t;
      sum += (at < a.held ? a.state[(long long)at * W + c] : a.in[(long long)(at - a.held) * W + c]) * a.taps[j][c];
    }
    const long long o = (long long)t * W + c;
    a.h[o] += a.v[o] + st_silu(sum);
  }
  if (a.advance) {
    float s[ST_MAX_HELD];
    for (int i = 0; i < a.held; i++) {
      const int at = i + a.T;
      s[i] = at < a.held ? a.state[(long long)at * W + c] : a.in[(long long)(at - a.held) * W + c];
    }
    for (int i = 0; i < a.held; i++) a.state[(long long)i * W + c] = s[i];
  }
}

// The state after the first n[0] tokens of a window run without advance.
extern "C" __global__ void step_ple_commit(StPLE a, const long long *n) {
  STEP_NEXT();
  STEP_WAIT();
  const int W = a.S * a.D, c = blockIdx.x * blockDim.x + threadIdx.x, kept = (int)n[0];
  if (c >= W || kept <= 0) return;
  float s[ST_MAX_HELD];
  for (int i = 0; i < a.held; i++) {
    const int at = i + kept;
    s[i] = at < a.held ? a.state[(long long)at * W + c] : a.in[(long long)(at - a.held) * W + c];
  }
  for (int i = 0; i < a.held; i++) a.state[(long long)i * W + c] = s[i];
}

// ---------------------------------------------------------------------------
// The largest of each row of logits (T, V) F32, the earlier of equal ones:
// grid (64, T) blocks of 256 threads write (value, index) candidates, and
// step_argmax_merge, a block a row, picks.
extern "C" __global__ void step_argmax(const float *x, int V, float *val, int *idx) {
  STEP_NEXT();
  STEP_WAIT();
  const int parts = gridDim.x, per = (V + parts - 1) / parts, lo = blockIdx.x * per, hi = min(V, lo + per);
  __shared__ float bv[8];
  __shared__ int bi[8];
  x += (long long)blockIdx.y * V;
  float b = -INFINITY;
  int id = 1 << 30;
  for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    const float v = x[i];
    if (v > b) {
      b = v;
      id = i;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float b2 = __shfl_xor_sync(0xffffffffu, b, o);
    const int i2 = __shfl_xor_sync(0xffffffffu, id, o);
    if (b2 > b || (b2 == b && i2 < id)) {
      b = b2;
      id = i2;
    }
  }
  if ((threadIdx.x & 31) == 0) {
    bv[threadIdx.x >> 5] = b;
    bi[threadIdx.x >> 5] = id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; i++)
      if (bv[i] > b || (bv[i] == b && bi[i] < id)) {
        b = bv[i];
        id = bi[i];
      }
    val[blockIdx.y * parts + blockIdx.x] = b;
    idx[blockIdx.y * parts + blockIdx.x] = id;
  }
}

extern "C" __global__ void step_argmax_merge(const float *val, const int *idx, int parts, long long *out) {
  STEP_NEXT();
  STEP_WAIT();
  if (threadIdx.x != 0) return;
  val += blockIdx.x * parts;
  idx += blockIdx.x * parts;
  float b = val[0];
  int id = idx[0];
  for (int i = 1; i < parts; i++)
    if (val[i] > b || (val[i] == b && idx[i] < id)) {
      b = val[i];
      id = idx[i];
    }
  out[blockIdx.x] = id >= (1 << 30) ? 0 : id;
}

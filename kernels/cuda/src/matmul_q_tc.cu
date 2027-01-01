// Prefill matmul on tensor cores for quantized weights: GGUF Q4_0, Q5_0,
// Q8_0, Q4_K, Q5_K, Q6_K (layouts as matmul_q.cu / dequant.cu) and the
// canonical 4-bit GPTQ / AWQ weight (int4.cu). Ampere and newer only (the
// m16n8k16 mma): the loader leaves this module out of the compute_75 set.
//
//   out[m, n] = Σ_k x[m, k] · dequant(w)[n, k]     x (M, K) F32 or BF16, w (N, K)
//
// A block computes a BM (rows of x) × 128 (weight rows) tile with 8 warps
// (2 × 4) over K steps of 32. Each step, thread t decodes 16 consecutive
// weights of row t / 2 (half t % 2 of the 32) straight from the packed
// bytes, rounds them to 16 bits and stores them in shared memory; the x
// tile is read as float4 and rounded likewise. Both tiles are K-contiguous
// and double buffered, the raw bytes of the next step are fetched into
// registers before the current step's mma, as in conv16.cu.
//
// 16-bit compute: weights and activations round to F16 or BF16, products
// accumulate in F32. With F16 each x row is first scaled by a power of two
// (mmq_row_scale) so its largest magnitude lands below 2^14: no overflow,
// F16's 11-bit precision relative to the row's range; the output is scaled
// back exactly. BF16 needs no scale.
//
// Near-F32 compute (mmq_tc_<fmt>_s2_64, F32 x): every format's weight is a
// small integer code times a scale (minus a min) that is constant over 16
// or 32 consecutive k, so the B tile holds the codes, exact in F16, and the
// scales go to shared memory apart. Each scaled x value splits into
// hi = f16(x) and lo = f16(x − hi) (x to about 22 bits); two mma per k16
// step (hi · q, lo · q, products exact, F32 accumulation) give the step's
// partial sums, which are scaled per weight row and added to the F32
// accumulators; the min term is the row's F32 sum of x over the step times
// the min. The result is the F32 product up to F32 rounding.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <typename T> struct mmq_h;
template <> struct mmq_h<__nv_bfloat16> {
  static __device__ __forceinline__ unsigned pack(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned *>(&v);
  }
  static __device__ __forceinline__ void mma(float *d, const unsigned *a, const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
};
template <> struct mmq_h<__half> {
  static __device__ __forceinline__ unsigned pack(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned *>(&v);
  }
  static __device__ __forceinline__ void mma(float *d, const unsigned *a, const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
};

static __device__ __forceinline__ void mmq_ldm4(unsigned *r, const void *p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

static __device__ __forceinline__ float mmq_f16(unsigned short u) {
  __half_raw hr;
  hr.x = u;
  return __half2float((__half)hr);
}

// Activations: four consecutive values as floats.
static __device__ __forceinline__ float4 mmq_x4(const float *p) { return *reinterpret_cast<const float4 *>(p); }
static __device__ __forceinline__ float4 mmq_x4(const __nv_bfloat16 *p) {
  const uint2 u = *reinterpret_cast<const uint2 *>(p);
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                     __uint_as_float(u.y & 0xffff0000u));
}
static __device__ __forceinline__ void mmq_put(float *p, float v) { *p = v; }
static __device__ __forceinline__ void mmq_put(__nv_bfloat16 *p, float v) { *p = __float2bfloat16_rn(v); }

// 16 bytes from a 2-byte aligned address: four or five aligned 32-bit
// loads realigned by funnel shifts (a fifth word past the 16 bytes shares
// its aligned word with the last two of them, so it stays in the buffer).
static __device__ __forceinline__ uint4 mmq_ld16_a2(const unsigned char *p) {
  const unsigned *a = reinterpret_cast<const unsigned *>(reinterpret_cast<size_t>(p) & ~(size_t)3);
  const unsigned w0 = __ldg(a), w1 = __ldg(a + 1), w2 = __ldg(a + 2), w3 = __ldg(a + 3);
  if ((reinterpret_cast<size_t>(p) & 2) == 0) return make_uint4(w0, w1, w2, w3);
  const unsigned w4 = __ldg(a + 4);
  return make_uint4(__funnelshift_r(w0, w1, 16), __funnelshift_r(w1, w2, 16), __funnelshift_r(w2, w3, 16),
                    __funnelshift_r(w3, w4, 16));
}
static __device__ __forceinline__ unsigned mmq_byte(const uint4 &q, int i) {
  const unsigned w = i < 4 ? q.x : i < 8 ? q.y : i < 12 ? q.z : q.w;
  return (w >> (8 * (i & 3))) & 0xffu;
}

// Formats. load(): fetch what thread (row n, chunk c of 32, half h) needs
// into registers; decode(): its 16 weights, k = 32c + 16h + i.
// rowBytes = bytes per weight row; s, z, G only for INT4.
// For the near-F32 kernel: codes() gives the 16 integer codes q and
// scale() / minv() the weight = scale · q − minv (the same for all 16;
// minv the same over the 32 of chunk c); kMin says whether minv is used.

struct FmtQ4_0 { // 32 / 18 B: [f16 d | qs[16]]
  struct Raw { uint4 q; float d; int sh; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const unsigned char *blk = row + c * 18;
    r.d = mmq_f16(__ldg(reinterpret_cast<const unsigned short *>(blk)));
    r.q = mmq_ld16_a2(blk + 2);
    r.sh = 4 * h;
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = r.d * (float)((int)((mmq_byte(r.q, i) >> r.sh) & 15u) - 8);
  }
  static constexpr bool kMin = false;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = (float)((int)((mmq_byte(r.q, i) >> r.sh) & 15u) - 8);
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.d; }
  static __device__ __forceinline__ float minv(const Raw &) { return 0.0f; }
};

struct FmtQ5_0 { // 32 / 22 B: [f16 d | u32 qh | qs[16]]
  struct Raw { uint4 q; float d; int sh; unsigned hb; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const unsigned char *blk = row + c * 22;
    const unsigned short *s = reinterpret_cast<const unsigned short *>(blk);
    r.d = mmq_f16(__ldg(s));
    r.hb = __ldg(s + 1 + h); // qh bits 16h .. 16h + 15
    r.q = mmq_ld16_a2(blk + 6);
    r.sh = 4 * h;
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const int q = (int)((mmq_byte(r.q, i) >> r.sh) & 15u) | (int)(((r.hb >> i) & 1u) << 4);
      v[i] = r.d * (float)(q - 16);
    }
  }
  static constexpr bool kMin = false;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++)
      v[i] = (float)(((int)((mmq_byte(r.q, i) >> r.sh) & 15u) | (int)(((r.hb >> i) & 1u) << 4)) - 16);
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.d; }
  static __device__ __forceinline__ float minv(const Raw &) { return 0.0f; }
};

struct FmtQ8_0 { // 32 / 34 B: [f16 d | int8 qs[32]]
  struct Raw { uint4 q; float d; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const unsigned char *blk = row + c * 34;
    r.d = mmq_f16(__ldg(reinterpret_cast<const unsigned short *>(blk)));
    r.q = mmq_ld16_a2(blk + 2 + 16 * h);
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = r.d * (float)(signed char)mmq_byte(r.q, i);
  }
  static constexpr bool kMin = false;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = (float)(signed char)mmq_byte(r.q, i);
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.d; }
  static __device__ __forceinline__ float minv(const Raw &) { return 0.0f; }
};

// K-quant 6-bit scale / min of sub-block j from the 12 scale bytes.
static __device__ __forceinline__ void mmq_k4_scale(int j, const unsigned char *sc, unsigned &s, unsigned &m) {
  if (j < 4) {
    s = sc[j] & 63u;
    m = sc[j + 4] & 63u;
  } else {
    s = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4);
    m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
  }
}

// Q4_K / Q5_K header: d, dmin and sub-block j's scale and min (blk 4-byte aligned).
static __device__ __forceinline__ void mmq_k4_head(const unsigned char *blk, int j, float &dl, float &ml) {
  const unsigned hd = __ldg(reinterpret_cast<const unsigned *>(blk));
  const unsigned *sw = reinterpret_cast<const unsigned *>(blk + 4);
  unsigned w3[3] = {__ldg(sw), __ldg(sw + 1), __ldg(sw + 2)};
  const unsigned char *sc = reinterpret_cast<const unsigned char *>(w3);
  unsigned s, m;
  mmq_k4_scale(j, sc, s, m);
  dl = mmq_f16((unsigned short)(hd & 0xffffu)) * (float)s;
  ml = mmq_f16((unsigned short)(hd >> 16)) * (float)m;
}

struct FmtQ4_K { // 256 / 144 B: [f16 d | f16 dmin | scales[12] | qs[128]]
  struct Raw { uint4 q; float dl, ml; int sh; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const int b = c >> 3, j = c & 7;
    const unsigned char *blk = row + b * 144;
    mmq_k4_head(blk, j, r.dl, r.ml);
    r.q = __ldg(reinterpret_cast<const uint4 *>(blk + 16 + (j >> 1) * 32 + 16 * h));
    r.sh = 4 * (j & 1);
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = r.dl * (float)((mmq_byte(r.q, i) >> r.sh) & 15u) - r.ml;
  }
  static constexpr bool kMin = true;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = (float)((mmq_byte(r.q, i) >> r.sh) & 15u);
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.dl; }
  static __device__ __forceinline__ float minv(const Raw &r) { return r.ml; }
};

struct FmtQ5_K { // 256 / 176 B: [f16 d | f16 dmin | scales[12] | qh[32] | qs[128]]
  struct Raw { uint4 q, qh; float dl, ml; int sh, j; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const int b = c >> 3, j = c & 7;
    const unsigned char *blk = row + b * 176;
    mmq_k4_head(blk, j, r.dl, r.ml);
    r.qh = __ldg(reinterpret_cast<const uint4 *>(blk + 16 + 16 * h));
    r.q = __ldg(reinterpret_cast<const uint4 *>(blk + 48 + (j >> 1) * 32 + 16 * h));
    r.sh = 4 * (j & 1);
    r.j = j;
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const unsigned q = ((mmq_byte(r.q, i) >> r.sh) & 15u) | (((mmq_byte(r.qh, i) >> r.j) & 1u) << 4);
      v[i] = r.dl * (float)q - r.ml;
    }
  }
  static constexpr bool kMin = true;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++)
      v[i] = (float)(((mmq_byte(r.q, i) >> r.sh) & 15u) | (((mmq_byte(r.qh, i) >> r.j) & 1u) << 4));
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.dl; }
  static __device__ __forceinline__ float minv(const Raw &r) { return r.ml; }
};

struct FmtQ6_K { // 256 / 210 B: [ql[128] | qh[64] | int8 scales[16] | f16 d]
  struct Raw { uint4 ql, qh; float ds; int shl, shh; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const int b = c >> 3, half = (c >> 2) & 1, g = c & 3;
    const unsigned char *blk = row + b * 210;
    const float d = mmq_f16(__ldg(reinterpret_cast<const unsigned short *>(blk + 208)));
    r.ds = d * (float)(signed char)__ldg(blk + 192 + half * 8 + 2 * g + h);
    r.ql = mmq_ld16_a2(blk + half * 64 + (g & 1) * 32 + 16 * h);
    r.qh = mmq_ld16_a2(blk + 128 + half * 32 + 16 * h);
    r.shl = 4 * (g >> 1);
    r.shh = 2 * g;
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const int q = (int)((mmq_byte(r.ql, i) >> r.shl) & 15u) | (int)(((mmq_byte(r.qh, i) >> r.shh) & 3u) << 4);
      v[i] = r.ds * (float)(q - 32);
    }
  }
  static constexpr bool kMin = false;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++)
      v[i] = (float)(((int)((mmq_byte(r.ql, i) >> r.shl) & 15u) | (int)(((mmq_byte(r.qh, i) >> r.shh) & 3u) << 4)) - 32);
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.ds; }
  static __device__ __forceinline__ float minv(const Raw &) { return 0.0f; }
};

struct FmtInt4 { // codes U32 (N, K/8), scales / zeros F32 (N, K/G)
  struct Raw { uint2 q; float s, z; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int n, int K,
                                              const float *s, const float *z, int G) {
    r.q = __ldg(reinterpret_cast<const uint2 *>(row) + 2 * c + h);
    const long long g = (long long)n * (K / G) + (32 * c) / G;
    r.s = __ldg(s + g);
    r.z = __ldg(z + g);
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const unsigned w = i < 8 ? r.q.x : r.q.y;
      v[i] = r.s * ((float)((w >> (4 * (i & 7))) & 15u) - r.z);
    }
  }
  static constexpr bool kMin = true;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const unsigned w = i < 8 ? r.q.x : r.q.y;
      v[i] = (float)((w >> (4 * (i & 7))) & 15u);
    }
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.s; }
  static __device__ __forceinline__ float minv(const Raw &r) { return r.s * r.z; }
};

template <class F, typename XT, typename T, typename O, int BM>
static __device__ __forceinline__ void mmq_tc_body(const XT *__restrict__ x, const unsigned char *__restrict__ w,
                                                   const float *__restrict__ s, const float *__restrict__ z,
                                                   const float *__restrict__ rs, O *__restrict__ out, int M, int N,
                                                   int K, int G, long long rowBytes) {
  constexpr int BN = 128, BK = 32, KP = BK + 8; // padded rows: ldmatrix without bank conflicts
  constexpr int WM = BM / 2, WN = BN / 4, MT = WM / 16, NT = WN / 8;
  constexpr int A_PER = BM * BK / 4 / 256; // float4 chunks of the x tile per thread
  static_assert(WM % 16 == 0 && A_PER >= 1, "tile");
  __shared__ __align__(16) unsigned short As[2][BM][KP];
  __shared__ __align__(16) unsigned short Bs[2][BN][KP];

  const int t = threadIdx.x, lane = t % 32, warp = t / 32, wm = warp / 4, wn = warp % 4;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int bn = n0 + t / 2, bh = t & 1;
  const bool bin = bn < N;
  const unsigned char *wrow = w + (long long)(bin ? bn : 0) * rowBytes;

  float sc[A_PER];
  const XT *xr[A_PER];
#pragma unroll
  for (int j = 0; j < A_PER; j++) {
    const int e = t + 256 * j, m = m0 + e / 8;
    sc[j] = m < M ? (rs ? rs[m] : 1.0f) : 0.0f;
    xr[j] = x + (long long)(m < M ? m : 0) * K + (e % 8) * 4;
  }

  float4 ra[A_PER];
  typename F::Raw rb;
  auto loadTile = [&](int c) {
#pragma unroll
    for (int j = 0; j < A_PER; j++) ra[j] = mmq_x4(xr[j] + c * BK);
    if (bin) F::load(rb, wrow, c, bh, bn, K, s, z, G);
  };
  auto storeTile = [&](int buf) {
#pragma unroll
    for (int j = 0; j < A_PER; j++) {
      const int e = t + 256 * j;
      const float4 v = ra[j];
      const float f = sc[j];
      *reinterpret_cast<uint2 *>(&As[buf][e / 8][(e % 8) * 4]) =
          make_uint2(mmq_h<T>::pack(v.x * f, v.y * f), mmq_h<T>::pack(v.z * f, v.w * f));
    }
    unsigned p[8];
    if (bin) {
      float v[16];
      F::decode(rb, v, 0);
#pragma unroll
      for (int i = 0; i < 8; i++) p[i] = mmq_h<T>::pack(v[2 * i], v[2 * i + 1]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) p[i] = 0u;
    }
    *reinterpret_cast<uint4 *>(&Bs[buf][t / 2][16 * bh]) = make_uint4(p[0], p[1], p[2], p[3]);
    *reinterpret_cast<uint4 *>(&Bs[buf][t / 2][16 * bh + 8]) = make_uint4(p[4], p[5], p[6], p[7]);
  };

  const int iters = K / BK;
  loadTile(0);
  storeTile(0);
  __syncthreads();

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int k = 0; k < 4; k++) acc[i][j][k] = 0.0f;

  for (int it = 0; it < iters; it++) {
    const int buf = it & 1;
    const bool more = it + 1 < iters;
    if (more) loadTile(it + 1);
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      unsigned a[MT][4], b[NT][2];
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
        mmq_ldm4(a[mt], &As[buf][wm * WM + mt * 16 + lane % 16][ks + (lane / 16) * 8]);
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        unsigned q[4];
        mmq_ldm4(q, &Bs[buf][wn * WN + nt * 8 + lane % 8 + (lane >> 4) * 8][ks + ((lane >> 3) & 1) * 8]);
        b[nt][0] = q[0], b[nt][1] = q[1], b[nt + 1][0] = q[2], b[nt + 1][1] = q[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) mmq_h<T>::mma(acc[mt][nt], a[mt], b[nt]);
    }
    if (more) storeTile(buf ^ 1);
    __syncthreads();
  }

  // Accumulator i of an m16n8 tile: row lane / 4 (+ 8 for i >= 2), column
  // 2 (lane % 4) + i % 2.
#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const int m = m0 + wm * WM + mt * 16 + lane / 4 + i * 4;
      if (m >= M) continue;
      const float inv = rs ? 1.0f / rs[m] : 1.0f;
      O *orow = out + (long long)m * N;
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int n = n0 + wn * WN + nt * 8 + (lane % 4) * 2 + j;
          if (n < N) mmq_put(orow + n, acc[mt][nt][i + j] * inv);
        }
    }
}

#define MMQ_TC(NAME, F, XT, T, O, BM)                                                                              \
  extern "C" __global__ void __launch_bounds__(256, 2)                                                             \
      NAME(const XT *x, const unsigned char *w, const float *s, const float *z, const float *rs, O *out, int M,    \
           int N, int K, int G, long long rowBytes) {                                                              \
    mmq_tc_body<F, XT, T, O, BM>(x, w, s, z, rs, out, M, N, K, G, rowBytes);                                       \
  }
#define MMQ_TC_TILES(SFX, F, XT, T, O)                                                                             \
  MMQ_TC(mmq_tc_##SFX##_128, F, XT, T, O, 128)                                                                     \
  MMQ_TC(mmq_tc_##SFX##_64, F, XT, T, O, 64)
#define MMQ_TC_FMT(FN, F)                                                                                          \
  MMQ_TC_TILES(FN##_f16, F, float, __half, float)                                                                  \
  MMQ_TC_TILES(FN##_bf16, F, float, __nv_bfloat16, float)
MMQ_TC_FMT(q4_0, FmtQ4_0)
MMQ_TC_FMT(q5_0, FmtQ5_0)
MMQ_TC_FMT(q8_0, FmtQ8_0)
MMQ_TC_FMT(q4_k, FmtQ4_K)
MMQ_TC_FMT(q5_k, FmtQ5_K)
MMQ_TC_FMT(q6_k, FmtQ6_K)
MMQ_TC_FMT(int4, FmtInt4)
// BF16 activations and output (MatMulInt4 on BF16 x).
MMQ_TC_TILES(int4_bf16x, FmtInt4, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16)

// The near-F32 kernel (see the top): F32 x scaled by rs (mmq_row_scale),
// 64-row tiles only (the hi and lo x tiles, the code tile and the scales
// take 44.5 KiB of the 48 of static shared memory).
template <class F>
static __device__ __forceinline__ void mmq_tc_s2_body(const float *__restrict__ x, const unsigned char *__restrict__ w,
                                                      const float *__restrict__ s, const float *__restrict__ z,
                                                      const float *__restrict__ rs, float *__restrict__ out, int M,
                                                      int N, int K, int G, long long rowBytes) {
  constexpr int BM = 64, BN = 128, BK = 32, KP = BK + 8;
  constexpr int WM = BM / 2, WN = BN / 4, MT = WM / 16, NT = WN / 8;
  constexpr int A_PER = BM * BK / 4 / 256;
  __shared__ __align__(16) unsigned short Ah[2][BM][KP];
  __shared__ __align__(16) unsigned short Al[2][BM][KP];
  __shared__ __align__(16) unsigned short Bs[2][BN][KP];
  __shared__ __align__(16) float Ds[2][2][BN]; // scale of weight row n for k16 half h: Ds[buf][h][n]
  __shared__ __align__(16) float Ms[2][BN];    // min of weight row n over the step
  __shared__ float Sx[2][BM];                  // Σ over the step of row m's scaled x

  const int t = threadIdx.x, lane = t % 32, warp = t / 32, wm = warp / 4, wn = warp % 4;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int bn = n0 + t / 2, bh = t & 1;
  const bool bin = bn < N;
  const unsigned char *wrow = w + (long long)(bin ? bn : 0) * rowBytes;

  float sc[A_PER];
  const float *xr[A_PER];
#pragma unroll
  for (int j = 0; j < A_PER; j++) {
    const int e = t + 256 * j, m = m0 + e / 8;
    sc[j] = m < M ? rs[m] : 0.0f;
    xr[j] = x + (long long)(m < M ? m : 0) * K + (e % 8) * 4;
  }

  float4 ra[A_PER];
  typename F::Raw rb;
  auto loadTile = [&](int c) {
#pragma unroll
    for (int j = 0; j < A_PER; j++) ra[j] = mmq_x4(xr[j] + c * BK);
    if (bin) F::load(rb, wrow, c, bh, bn, K, s, z, G);
  };
  auto storeTile = [&](int buf) {
#pragma unroll
    for (int j = 0; j < A_PER; j++) {
      const int e = t + 256 * j;
      const float f = sc[j];
      const float4 v = make_float4(ra[j].x * f, ra[j].y * f, ra[j].z * f, ra[j].w * f);
      const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
      const float2 g0 = __half22float2(h0), g1 = __half22float2(h1);
      const __half2 l0 = __floats2half2_rn(v.x - g0.x, v.y - g0.y), l1 = __floats2half2_rn(v.z - g1.x, v.w - g1.y);
      *reinterpret_cast<uint2 *>(&Ah[buf][e / 8][(e % 8) * 4]) =
          make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
      *reinterpret_cast<uint2 *>(&Al[buf][e / 8][(e % 8) * 4]) =
          make_uint2(*reinterpret_cast<const unsigned *>(&l0), *reinterpret_cast<const unsigned *>(&l1));
      if (F::kMin) { // the 8 lanes of a row are lanes 8i .. 8i + 7
        float r = (v.x + v.y) + (v.z + v.w);
        r += __shfl_xor_sync(0xffffffffu, r, 1);
        r += __shfl_xor_sync(0xffffffffu, r, 2);
        r += __shfl_xor_sync(0xffffffffu, r, 4);
        if ((t & 7) == 0) Sx[buf][e / 8] = r;
      }
    }
    unsigned p[8];
    float d = 0.0f, mn = 0.0f;
    if (bin) {
      float v[16];
      F::codes(rb, v);
#pragma unroll
      for (int i = 0; i < 8; i++) p[i] = mmq_h<__half>::pack(v[2 * i], v[2 * i + 1]);
      d = F::scale(rb);
      mn = F::minv(rb);
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) p[i] = 0u;
    }
    *reinterpret_cast<uint4 *>(&Bs[buf][t / 2][16 * bh]) = make_uint4(p[0], p[1], p[2], p[3]);
    *reinterpret_cast<uint4 *>(&Bs[buf][t / 2][16 * bh + 8]) = make_uint4(p[4], p[5], p[6], p[7]);
    Ds[buf][bh][t / 2] = d;
    if (F::kMin && bh == 0) Ms[buf][t / 2] = mn;
  };

  const int iters = K / BK;
  loadTile(0);
  storeTile(0);
  __syncthreads();

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int k = 0; k < 4; k++) acc[i][j][k] = 0.0f;

  // Accumulator i of an m16n8 tile: row lane / 4 (+ 8 for i >= 2), column
  // 2 (lane % 4) + i % 2.
  const int cb = wn * WN + (lane % 4) * 2, rb0 = wm * WM + lane / 4;
  for (int it = 0; it < iters; it++) {
    const int buf = it & 1;
    const bool more = it + 1 < iters;
    if (more) loadTile(it + 1);
    if (F::kMin) {
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        const float s0 = Sx[buf][rb0 + mt * 16], s1 = Sx[buf][rb0 + mt * 16 + 8];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          const float2 mv = *reinterpret_cast<const float2 *>(&Ms[buf][cb + nt * 8]);
          acc[mt][nt][0] -= mv.x * s0;
          acc[mt][nt][1] -= mv.y * s0;
          acc[mt][nt][2] -= mv.x * s1;
          acc[mt][nt][3] -= mv.y * s1;
        }
      }
    }
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      unsigned ah[MT][4], al[MT][4], b[NT][2];
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        mmq_ldm4(ah[mt], &Ah[buf][wm * WM + mt * 16 + lane % 16][ks + (lane / 16) * 8]);
        mmq_ldm4(al[mt], &Al[buf][wm * WM + mt * 16 + lane % 16][ks + (lane / 16) * 8]);
      }
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        unsigned q[4];
        mmq_ldm4(q, &Bs[buf][wn * WN + nt * 8 + lane % 8 + (lane >> 4) * 8][ks + ((lane >> 3) & 1) * 8]);
        b[nt][0] = q[0], b[nt][1] = q[1], b[nt + 1][0] = q[2], b[nt + 1][1] = q[3];
      }
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        const float2 dv = *reinterpret_cast<const float2 *>(&Ds[buf][ks / 16][cb + nt * 8]);
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          mmq_h<__half>::mma(p, al[mt], b[nt]);
          mmq_h<__half>::mma(p, ah[mt], b[nt]);
          acc[mt][nt][0] = fmaf(dv.x, p[0], acc[mt][nt][0]);
          acc[mt][nt][1] = fmaf(dv.y, p[1], acc[mt][nt][1]);
          acc[mt][nt][2] = fmaf(dv.x, p[2], acc[mt][nt][2]);
          acc[mt][nt][3] = fmaf(dv.y, p[3], acc[mt][nt][3]);
        }
      }
    }
    if (more) storeTile(buf ^ 1);
    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const int m = m0 + rb0 + mt * 16 + i * 4;
      if (m >= M) continue;
      const float inv = 1.0f / rs[m];
      float *orow = out + (long long)m * N;
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int n = n0 + cb + nt * 8 + j;
          if (n < N) orow[n] = acc[mt][nt][i + j] * inv;
        }
    }
}

#define MMQ_TC_S2(FN, F)                                                                                           \
  extern "C" __global__ void __launch_bounds__(256, 2)                                                             \
      mmq_tc_##FN##_s2_64(const float *x, const unsigned char *w, const float *s, const float *z, const float *rs, \
                          float *out, int M, int N, int K, int G, long long rowBytes) {                            \
    mmq_tc_s2_body<F>(x, w, s, z, rs, out, M, N, K, G, rowBytes);                                                  \
  }
MMQ_TC_S2(q4_0, FmtQ4_0)
MMQ_TC_S2(q5_0, FmtQ5_0)
MMQ_TC_S2(q8_0, FmtQ8_0)
MMQ_TC_S2(q4_k, FmtQ4_K)
MMQ_TC_S2(q5_k, FmtQ5_K)
MMQ_TC_S2(q6_k, FmtQ6_K)
MMQ_TC_S2(int4, FmtInt4)

// rs[m] = 2^e with e chosen so that max_k |x[m, k]| · rs[m] < 2^14 (1 for
// a zero or non-finite row): the F16 kernels' exact row scale. One block
// of 256 threads per row.
extern "C" __global__ void mmq_row_scale(const float *x, float *rs, int M, int K) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const float *r = x + (long long)m * K;
  float mx = 0.0f;
  for (int k = threadIdx.x; k < K; k += 256) mx = fmaxf(mx, fabsf(r[k]));
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  __shared__ float red[8];
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = mx;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]);
    float v = 1.0f;
    if (mx > 0.0f && mx <= 3.0e38f) {
      int e;
      frexpf(mx, &e); // mx < 2^e
      int p = 14 - e;
      p = p > 100 ? 100 : p;
      v = ldexpf(1.0f, p);
    }
    rs[m] = v;
  }
}

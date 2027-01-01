// Prefill matmul on tensor cores for quantized weights: GGUF Q4_0, Q4_1,
// Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (layouts as dequant.cu) and the
// canonical 4-bit GPTQ / AWQ weight (int4.cu). Ampere and newer only (the
// m16n8k16 mma): the loader leaves this module out of the compute_75 set.
//
//   out[m, n] = Σ_k x[m, k] · dequant(w)[n, k]     x (M, K) F32 or BF16, w (N, K)
//
// A block computes a BM (rows of x: 32, 64 or 128) × 128 (weight rows)
// tile with 8 warps (2 × 4) over K steps of 32 (split over gridDim.z for
// few rows, see mmq_split; 16 rows or fewer take the small-row kernels
// mmq_sr_* further down). Each step, thread t decodes 16 consecutive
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
// Near-F32 compute (mmq_tc_<fmt>_s2_<BM>, F32 x): every format's weight is a
// small integer code times a scale (minus a min) that is constant over 16
// or 32 consecutive k, so the B tile holds the codes, exact in F16, and the
// scales go to shared memory apart. Each scaled x value splits into
// hi = f16(x) and lo = f16(x − hi) (x to about 22 bits); two mma per k16
// step (hi · q with F32 accumulation, products exact; lo · q with F16
// accumulation, which on GeForce cards runs at twice the rate, its sum of
// 16 products at most 8192 and F16's 11 bits relative to the lo part being
// about 2^-22 of the hi part's) give the step's partial sums, which are
// scaled per weight row and added to the F32 accumulators; the min term is
// the row's F32 sum of x over the step times the min. The result is the
// F32 product up to F32 rounding.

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

// d = a · b with F16 accumulation from zero (d: two F16 pairs, rows g and
// g + 8 of the m16n8 tile): the near-F32 kernels' lo part, whose products
// need only F16's precision relative to the hi part's.
static __device__ __forceinline__ void mmq_mma_f16acc(unsigned *d, const unsigned *a, const unsigned *b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
               : "=r"(d[0]), "=r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0u));
}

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

struct FmtQ4_1 { // 32 / 20 B: [f16 d | f16 m | qs[16]], weight d · q + m
  struct Raw { uint4 q; float d, m; int sh; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const unsigned char *blk = row + c * 20; // (4-byte aligned)
    const unsigned hd = __ldg(reinterpret_cast<const unsigned *>(blk));
    r.d = mmq_f16((unsigned short)(hd & 0xffffu));
    r.m = mmq_f16((unsigned short)(hd >> 16));
    r.q = mmq_ld16_a2(blk + 4);
    r.sh = 4 * h;
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = r.d * (float)((mmq_byte(r.q, i) >> r.sh) & 15u) + r.m;
  }
  static constexpr bool kMin = true;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = (float)((mmq_byte(r.q, i) >> r.sh) & 15u);
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.d; }
  static __device__ __forceinline__ float minv(const Raw &r) { return -r.m; }
};

struct FmtQ5_1 { // 32 / 24 B: [f16 d | f16 m | u32 qh | qs[16]], weight d · q + m
  struct Raw { uint4 q; float d, m; int sh; unsigned hb; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const unsigned char *blk = row + c * 24; // (4-byte aligned)
    const unsigned hd = __ldg(reinterpret_cast<const unsigned *>(blk));
    r.d = mmq_f16((unsigned short)(hd & 0xffffu));
    r.m = mmq_f16((unsigned short)(hd >> 16));
    r.hb = __ldg(reinterpret_cast<const unsigned short *>(blk + 4) + h); // qh bits 16h .. 16h + 15
    r.q = mmq_ld16_a2(blk + 8);
    r.sh = 4 * h;
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const unsigned q = ((mmq_byte(r.q, i) >> r.sh) & 15u) | (((r.hb >> i) & 1u) << 4);
      v[i] = r.d * (float)q + r.m;
    }
  }
  static constexpr bool kMin = true;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = (float)(((mmq_byte(r.q, i) >> r.sh) & 15u) | (((r.hb >> i) & 1u) << 4));
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.d; }
  static __device__ __forceinline__ float minv(const Raw &r) { return -r.m; }
};

// Q2_K / Q3_K: 256 = 2 halves of 128, each 4 runs j of 32 (2-bit field at
// shift 2j of qs[32 · half + 16 · sub + l], l < 16), each 2 sub-blocks of 16
// with their own scale: chunk c of a super-block is half c / 4, run c % 4,
// and its k16 half h is sub-block 8 · half + 2j + h.
struct FmtQ2_K { // 256 / 84 B: [scales[16] (scale | min << 4) | qs[64] | f16 d | f16 dmin]
  struct Raw { uint4 q; float dl, ml; int sh; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const int b = c >> 3, half = (c >> 2) & 1, j = c & 3;
    const unsigned char *blk = row + b * 84; // (4-byte aligned)
    const unsigned hd = __ldg(reinterpret_cast<const unsigned *>(blk + 80));
    const unsigned sc = __ldg(blk + half * 8 + 2 * j + h);
    r.dl = mmq_f16((unsigned short)(hd & 0xffffu)) * (float)(sc & 15u);
    r.ml = mmq_f16((unsigned short)(hd >> 16)) * (float)(sc >> 4);
    r.q = mmq_ld16_a2(blk + 16 + half * 32 + 16 * h);
    r.sh = 2 * j;
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = r.dl * (float)((mmq_byte(r.q, i) >> r.sh) & 3u) - r.ml;
  }
  static constexpr bool kMin = true; // (the min changes every 16: see mmq_minh)
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = (float)((mmq_byte(r.q, i) >> r.sh) & 3u);
  }
  static __device__ __forceinline__ float scale(const Raw &r) { return r.dl; }
  static __device__ __forceinline__ float minv(const Raw &r) { return r.ml; }
};

struct FmtQ3_K { // 256 / 110 B: [hmask[32] | qs[64] | scales[12] (16 x 6 bit) | f16 d]
  struct Raw { uint4 q, hm; float ds; int sh, hb; };
  static __device__ __forceinline__ void load(Raw &r, const unsigned char *row, int c, int h, int, int, const float *,
                                              const float *, int) {
    const int b = c >> 3, half = (c >> 2) & 1, j = c & 3;
    const unsigned char *blk = row + b * 110; // (2-byte aligned)
    // Scale is = 8 · half + 2j + h: low 4 bits from byte (g & 1) · 4 + w
    // (shifted 4 for g >= 2), high 2 from byte 8 + w at shift 2g, g = is / 4,
    // w = is % 4 (ggml's Q3_K scale shuffle, as dequant.cu's q3k_scale).
    const int is = half * 8 + 2 * j + h, g = is >> 2, w = is & 3;
    const unsigned lo = __ldg(blk + 96 + (g & 1) * 4 + w) >> (4 * (g >> 1));
    const unsigned hi = __ldg(blk + 104 + w) >> (2 * g);
    const int sc = (int)((lo & 15u) | ((hi & 3u) << 4)) - 32;
    r.ds = mmq_f16(__ldg(reinterpret_cast<const unsigned short *>(blk + 108))) * (float)sc;
    r.q = mmq_ld16_a2(blk + 32 + half * 32 + 16 * h);
    r.hm = mmq_ld16_a2(blk + 16 * h);
    r.sh = 2 * j;
    r.hb = c & 7; // hmask bit: the chunk within the super-block
  }
  static __device__ __forceinline__ int code(const Raw &r, int i) {
    return (int)((mmq_byte(r.q, i) >> r.sh) & 3u) - (((mmq_byte(r.hm, i) >> r.hb) & 1u) ? 0 : 4);
  }
  static __device__ __forceinline__ void decode(const Raw &r, float *v, int) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = r.ds * (float)code(r, i);
  }
  static constexpr bool kMin = false;
  static __device__ __forceinline__ void codes(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = (float)code(r, i);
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

// Split K (gridDim.z > 1, the small-row path): block z takes the K steps
// [z·per, min(iters, (z + 1)·per)), per = ceil(iters / gridDim.z) (the
// launcher picks gridDim.z so none is empty), and writes its F32 partial
// tile, already scaled back, to ws[z][M][N]; mmq_splitk_sum_* adds the
// partials in order and rounds once to the output type.
static __device__ __forceinline__ void mmq_split(int iters, int &itb, int &ite) {
  const int per = (iters + (int)gridDim.z - 1) / (int)gridDim.z;
  itb = (int)blockIdx.z * per;
  ite = min(iters, itb + per);
}

// Output element (m, n) of the block's tile: to out, or to the split's
// partial in ws.
template <typename O>
static __device__ __forceinline__ void mmq_out(O *out, float *ws, int M, int N, int m, int n, float v) {
  if (gridDim.z > 1)
    ws[((long long)blockIdx.z * M + m) * N + n] = v;
  else
    mmq_put(out + (long long)m * N + n, v);
}

template <class F, typename XT, typename T, typename O, int BM>
static __device__ __forceinline__ void mmq_tc_body(const XT *__restrict__ x, const unsigned char *__restrict__ w,
                                                   const float *__restrict__ s, const float *__restrict__ z,
                                                   const float *__restrict__ rs, O *__restrict__ out,
                                                   float *__restrict__ ws, int M, int N, int K, int G,
                                                   long long rowBytes) {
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
    for (int j = 0; j < A_PER; j++) ra[j] = mmq_x4(xr[j] + c * BK); // (rows past M read row 0, scaled by 0)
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

  int itb, ite;
  mmq_split(K / BK, itb, ite);
  loadTile(itb);
  storeTile(0);
  __syncthreads();

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int k = 0; k < 4; k++) acc[i][j][k] = 0.0f;

  for (int it = itb; it < ite; it++) {
    const int buf = (it - itb) & 1;
    const bool more = it + 1 < ite;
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
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int n = n0 + wn * WN + nt * 8 + (lane % 4) * 2 + j;
          if (n < N) mmq_out(out, ws, M, N, m, n, acc[mt][nt][i + j] * inv);
        }
    }
}

#define MMQ_TC(NAME, F, XT, T, O, BM)                                                                              \
  extern "C" __global__ void __launch_bounds__(256, 2)                                                             \
      NAME(const XT *x, const unsigned char *w, const float *s, const float *z, const float *rs, O *out,           \
           float *ws, int M, int N, int K, int G, long long rowBytes) {                                            \
    mmq_tc_body<F, XT, T, O, BM>(x, w, s, z, rs, out, ws, M, N, K, G, rowBytes);                                   \
  }
#define MMQ_TC_TILES(SFX, F, XT, T, O)                                                                             \
  MMQ_TC(mmq_tc_##SFX##_128, F, XT, T, O, 128)                                                                     \
  MMQ_TC(mmq_tc_##SFX##_64, F, XT, T, O, 64)                                                                       \
  MMQ_TC(mmq_tc_##SFX##_32, F, XT, T, O, 32)
#define MMQ_TC_FMT(FN, F)                                                                                          \
  MMQ_TC_TILES(FN##_f16, F, float, __half, float)                                                                  \
  MMQ_TC_TILES(FN##_bf16, F, float, __nv_bfloat16, float)
MMQ_TC_FMT(q4_0, FmtQ4_0)
MMQ_TC_FMT(q5_0, FmtQ5_0)
MMQ_TC_FMT(q8_0, FmtQ8_0)
MMQ_TC_FMT(q4_k, FmtQ4_K)
MMQ_TC_FMT(q5_k, FmtQ5_K)
MMQ_TC_FMT(q6_k, FmtQ6_K)
MMQ_TC_FMT(q4_1, FmtQ4_1)
MMQ_TC_FMT(q5_1, FmtQ5_1)
MMQ_TC_FMT(q2_k, FmtQ2_K)
MMQ_TC_FMT(q3_k, FmtQ3_K)
MMQ_TC_FMT(int4, FmtInt4)
// BF16 activations and output (MatMulInt4 on BF16 x).
MMQ_TC_TILES(int4_bf16x, FmtInt4, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16)

// The near-F32 kernel (see the top): F32 x scaled by rs (mmq_row_scale).
// NTH threads make a BM x NTH / 2 tile, warps (NTH / 128) x 4: 32 x 128
// and 64 x 128 with 256 threads, 128 x 256 with 512 (each warp 32 x 64).
// The tiles live in dynamic shared memory (mmq_s2_smem bytes: the hi and
// lo x tiles, the code tile and the scales; 44.5 KiB at 64 x 128, 87 KiB
// at 128 x 256, which needs the opt-in past 48 KiB).
// H is the mins per 32-k step (mmq_minh): 2 keeps the min and Σ x per k16
// half.
template <int BM, int NTH, int H = 1> struct mmq_s2_smem {
  static constexpr int BN = NTH / 2, KP = 40;
  static constexpr int A = 2 * BM * KP * 2, B = 2 * BN * KP * 2, D = 2 * 2 * BN * 4, Mn = 2 * H * BN * 4,
                       S = 2 * H * BM * 4;
  static constexpr int bytes = 2 * A + B + D + Mn + S;
};

// The mins a format has per 32 k: 1 (constant over the chunk), or 2 for
// Q2_K (one per sub-block of 16). mmqS2Smem in matmul_q_tc.go mirrors it.
template <class F> struct mmq_minh { static constexpr int v = 1; };
template <> struct mmq_minh<FmtQ2_K> { static constexpr int v = 2; };

template <class F, int BM, int NTH>
static __device__ __forceinline__ void mmq_tc_s2_body(const float *__restrict__ x, const unsigned char *__restrict__ w,
                                                      const float *__restrict__ s, const float *__restrict__ z,
                                                      const float *__restrict__ rs, float *__restrict__ out,
                                                      float *__restrict__ ws, int M, int N, int K, int G,
                                                      long long rowBytes) {
  constexpr int BN = NTH / 2, BK = 32, KP = BK + 8;
  constexpr int WM = BM / (NTH / 128), WN = BN / 4, MT = WM / 16, NT = WN / 8;
  constexpr int A_PER = BM * BK / 4 / NTH;
  static_assert(WM % 16 == 0 && A_PER >= 1 && NT % 2 == 0, "tile");
  constexpr int H = mmq_minh<F>::v;
  using L = mmq_s2_smem<BM, NTH, H>;
  extern __shared__ __align__(16) unsigned char mmq_dyn[];
  auto Ah = reinterpret_cast<unsigned short (*)[BM][KP]>(mmq_dyn);
  auto Al = reinterpret_cast<unsigned short (*)[BM][KP]>(mmq_dyn + L::A);
  auto Bs = reinterpret_cast<unsigned short (*)[BN][KP]>(mmq_dyn + 2 * L::A);
  auto Ds = reinterpret_cast<float (*)[2][BN]>(mmq_dyn + 2 * L::A + L::B); // scale of weight row n for k16 half h: Ds[buf][h][n]
  // Min of weight row n over the step (over k16 half h when H = 2): Ms[buf][h][n].
  auto Ms = reinterpret_cast<float (*)[H][BN]>(mmq_dyn + 2 * L::A + L::B + L::D);
  // Σ over the step (half h) of row m's scaled x: Sx[buf][h][m].
  auto Sx = reinterpret_cast<float (*)[H][BM]>(mmq_dyn + 2 * L::A + L::B + L::D + L::Mn);

  const int t = threadIdx.x, lane = t % 32, warp = t / 32, wm = warp / 4, wn = warp % 4;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int bn = n0 + t / 2, bh = t & 1;
  const bool bin = bn < N;
  const unsigned char *wrow = w + (long long)(bin ? bn : 0) * rowBytes;

  float sc[A_PER];
  const float *xr[A_PER];
#pragma unroll
  for (int j = 0; j < A_PER; j++) {
    const int e = t + NTH * j, m = m0 + e / 8;
    sc[j] = m < M ? rs[m] : 0.0f;
    xr[j] = x + (long long)(m < M ? m : 0) * K + (e % 8) * 4;
  }

  float4 ra[A_PER];
  typename F::Raw rb;
  auto loadTile = [&](int c) {
#pragma unroll
    for (int j = 0; j < A_PER; j++) ra[j] = mmq_x4(xr[j] + c * BK); // (rows past M read row 0, scaled by 0)
    if (bin) F::load(rb, wrow, c, bh, bn, K, s, z, G);
  };
  auto storeTile = [&](int buf) {
#pragma unroll
    for (int j = 0; j < A_PER; j++) {
      const int e = t + NTH * j;
      const float f = sc[j];
      const float4 v = make_float4(ra[j].x * f, ra[j].y * f, ra[j].z * f, ra[j].w * f);
      const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
      const float2 g0 = __half22float2(h0), g1 = __half22float2(h1);
      const __half2 l0 = __floats2half2_rn(v.x - g0.x, v.y - g0.y), l1 = __floats2half2_rn(v.z - g1.x, v.w - g1.y);
      *reinterpret_cast<uint2 *>(&Ah[buf][e / 8][(e % 8) * 4]) =
          make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
      *reinterpret_cast<uint2 *>(&Al[buf][e / 8][(e % 8) * 4]) =
          make_uint2(*reinterpret_cast<const unsigned *>(&l0), *reinterpret_cast<const unsigned *>(&l1));
      if (F::kMin) { // the 8 lanes of a row are lanes 8i .. 8i + 7 (4 per k16 half)
        float r = (v.x + v.y) + (v.z + v.w);
        r += __shfl_xor_sync(0xffffffffu, r, 1);
        r += __shfl_xor_sync(0xffffffffu, r, 2);
        if (H == 2) {
          if ((t & 3) == 0) Sx[buf][(t >> 2) & 1][e / 8] = r;
        } else {
          r += __shfl_xor_sync(0xffffffffu, r, 4);
          if ((t & 7) == 0) Sx[buf][0][e / 8] = r;
        }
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
    if (F::kMin && (H == 2 || bh == 0)) Ms[buf][H == 2 ? bh : 0][t / 2] = mn;
  };

  int itb, ite;
  mmq_split(K / BK, itb, ite);
  loadTile(itb);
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
  for (int it = itb; it < ite; it++) {
    const int buf = (it - itb) & 1;
    const bool more = it + 1 < ite;
    if (more) loadTile(it + 1);
    if (F::kMin) {
#pragma unroll
      for (int hh = 0; hh < H; hh++)
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          const float s0 = Sx[buf][hh][rb0 + mt * 16], s1 = Sx[buf][hh][rb0 + mt * 16 + 8];
#pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            const float2 mv = *reinterpret_cast<const float2 *>(&Ms[buf][hh][cb + nt * 8]);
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
          unsigned q[2];
          mmq_mma_f16acc(q, al[mt], b[nt]);
          mmq_h<__half>::mma(p, ah[mt], b[nt]);
          const float2 l0 = __half22float2(*reinterpret_cast<const __half2 *>(&q[0]));
          const float2 l1 = __half22float2(*reinterpret_cast<const __half2 *>(&q[1]));
          acc[mt][nt][0] = fmaf(dv.x, p[0] + l0.x, acc[mt][nt][0]);
          acc[mt][nt][1] = fmaf(dv.y, p[1] + l0.y, acc[mt][nt][1]);
          acc[mt][nt][2] = fmaf(dv.x, p[2] + l1.x, acc[mt][nt][2]);
          acc[mt][nt][3] = fmaf(dv.y, p[3] + l1.y, acc[mt][nt][3]);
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
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int n = n0 + cb + nt * 8 + j;
          if (n < N) mmq_out(out, ws, M, N, m, n, acc[mt][nt][i + j] * inv);
        }
    }
}

#define MMQ_TC_S2_TILE(FN, F, BM, NTH, MINB)                                                                       \
  extern "C" __global__ void __launch_bounds__(NTH, MINB)                                                          \
      mmq_tc_##FN##_s2_##BM(const float *x, const unsigned char *w, const float *s, const float *z,               \
                            const float *rs, float *out, float *ws, int M, int N, int K, int G, long long rowBytes) { \
    mmq_tc_s2_body<F, BM, NTH>(x, w, s, z, rs, out, ws, M, N, K, G, rowBytes);                                     \
  }
#define MMQ_TC_S2(FN, F)                                                                                           \
  MMQ_TC_S2_TILE(FN, F, 128, 512, 1)                                                                               \
  MMQ_TC_S2_TILE(FN, F, 64, 256, 2)                                                                                \
  MMQ_TC_S2_TILE(FN, F, 32, 256, 2)
MMQ_TC_S2(q4_0, FmtQ4_0)
MMQ_TC_S2(q5_0, FmtQ5_0)
MMQ_TC_S2(q8_0, FmtQ8_0)
MMQ_TC_S2(q4_k, FmtQ4_K)
MMQ_TC_S2(q5_k, FmtQ5_K)
MMQ_TC_S2(q6_k, FmtQ6_K)
MMQ_TC_S2(q4_1, FmtQ4_1)
MMQ_TC_S2(q5_1, FmtQ5_1)
MMQ_TC_S2(q2_k, FmtQ2_K)
MMQ_TC_S2(q3_k, FmtQ3_K)
MMQ_TC_S2(int4, FmtInt4)

// ---------------------------------------------------------------------------
// Small-row path (mmq_sr_<fmt>_<bf16|s2>_<NX>, M <= 8 NX rows, K % 64 == 0):
// the weight is the mma's A operand (16 weight rows) and x the B operand
// (8 x rows per NX), so a few rows fill the n8 side instead of wasting most
// of a 32- or 64-row tile. Nothing goes through shared memory in the K
// loop and no barrier stops it: each lane decodes its weights straight
// into A fragments and reads its x values straight into B fragments, and
// the block's 8 warps (and gridDim.z) split K, summed through shared
// memory at the end.
//
// K permutation: a 64-k step is four k16 mma (s = 0..3). Fragment position
// 2c + j and 2c + 8 + j (j = 0, 1) of lane column c = lane % 4 hold true
// k = kb + 16s + 4c + j and kb + 16s + 4c + 2 + j, for A and B alike, so
// mma s covers exactly the 16 k of run s (one weight scale), and a lane's
// B values are four consecutive x (one float4). (m16n8k16 fragments: A
// regs 0 / 1 rows g / g + 8 at k 2c, 2c + 1, regs 2 / 3 the same at k + 8;
// B regs 0 / 1 at k 2c, 2c + 1 and + 8 of column g.) Lane column c decodes run
// c (16 consecutive weights, the formats' load / decode above) for rows g
// and g + 8 (g = lane / 4), and a 4 x 4 transpose across the quad's lanes
// hands each lane its 4 values of every run.
//
// MODE 1 (BF16): the decoded weights and x round to BF16, F32 accumulation,
// as the BF16 tile kernels. MODE 2 (near F32): the codes in F16 (exact), x
// after the row scale as hi + lo F16 parts; per run, hi · q accumulates in
// F32 and lo · q (F16's precision is all it needs next to hi's) in F16,
// their sum scaled by the run's weight scale into F32, minus the min times
// the run's Σ x (a ones · x mma, the same hi + lo). The result is the F32
// product up to F32 rounding, as the near-F32 tile kernels.

// The pair of regs of group q (values 4q .. 4q + 3) of a lane's 8 packed regs.
static __device__ __forceinline__ uint2 mmq_grp(const unsigned *P, int q) {
  const unsigned x0 = q == 0 ? P[0] : q == 1 ? P[2] : q == 2 ? P[4] : P[6];
  const unsigned x1 = q == 0 ? P[1] : q == 1 ? P[3] : q == 2 ? P[5] : P[7];
  return make_uint2(x0, x1);
}

// T[s] = group c of lane s's P (lanes of one quad, c = lane % 4).
static __device__ __forceinline__ void mmq_quad_transpose(const unsigned *P, uint2 *T, int c) {
  const uint2 own = mmq_grp(P, c);
  T[0] = T[1] = T[2] = T[3] = own;
#pragma unroll
  for (int r = 1; r < 4; r++) {
    const int p = c ^ r;
    const uint2 snd = mmq_grp(P, p);
    uint2 rcv;
    rcv.x = __shfl_xor_sync(0xffffffffu, snd.x, r);
    rcv.y = __shfl_xor_sync(0xffffffffu, snd.y, r);
    if (p == 0) T[0] = rcv;
    if (p == 1) T[1] = rcv;
    if (p == 2) T[2] = rcv;
    if (p == 3) T[3] = rcv;
  }
}

// Four consecutive x values of row m (x rows past M are zeros) as floats.
template <typename XT>
static __device__ __forceinline__ float4 mmq_sr_x(const XT *x, bool in, long long off) {
  return in ? mmq_x4(x + off) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

template <class F, typename XT, int MODE, typename O, int NX>
static __device__ __forceinline__ void mmq_sr_body(const XT *__restrict__ x, const unsigned char *__restrict__ w,
                                                   const float *__restrict__ s, const float *__restrict__ z,
                                                   const float *__restrict__ rs, O *__restrict__ out,
                                                   float *__restrict__ ws, int M, int N, int K, int G,
                                                   long long rowBytes) {
  constexpr int WARPS = 8;
  __shared__ float red[WARPS][NX][4][32];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, c = lane % 4;
  const int n0 = blockIdx.x * 16;
  const int nr[2] = {n0 + g, n0 + g + 8};
  const bool nin[2] = {nr[0] < N, nr[1] < N};
  const unsigned char *wr[2] = {w + (long long)(nin[0] ? nr[0] : 0) * rowBytes,
                                w + (long long)(nin[1] ? nr[1] : 0) * rowBytes};
  bool xin[NX];
  float xs[NX];
  const XT *xr[NX];
#pragma unroll
  for (int j = 0; j < NX; j++) {
    const int m = 8 * j + g;
    xin[j] = m < M;
    xs[j] = (MODE == 2 && m < M) ? rs[m] : 1.0f;
    xr[j] = x + (long long)(m < M ? m : 0) * K + 4 * c;
  }

  // This warp's 64-k steps.
  const int steps = K / 64, parts = WARPS * (int)gridDim.z, part = (int)blockIdx.z * WARPS + warp;
  const int per = (steps + parts - 1) / parts;
  const int sb = part * per, se = min(steps, sb + per);

  float acc[NX][4];
#pragma unroll
  for (int j = 0; j < NX; j++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[j][i] = 0.0f;

  const unsigned ones[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u}; // F16 1.0 pairs
  // (Fetching a step ahead in registers measured no faster: the many
  // resident warps hide the loads' latency.)
#pragma unroll 1
  for (int st = sb; st < se; st++) {
    const int kb = st * 64;
    typename F::Raw raw[2];
#pragma unroll
    for (int r = 0; r < 2; r++)
      if (nin[r]) F::load(raw[r], wr[r], (kb >> 5) + (c >> 1), c & 1, nr[r], K, s, z, G);
    float4 xv[NX][4];
#pragma unroll
    for (int j = 0; j < NX; j++)
#pragma unroll
      for (int q = 0; q < 4; q++) xv[j][q] = mmq_sr_x(xr[j], xin[j], kb + 16 * q);

    // A fragments: T[r][s] = this lane's 4 values of run s for row r.
    uint2 T[2][4];
    float d[2], mn[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      float v[16];
      d[r] = 0.0f, mn[r] = 0.0f;
      if (nin[r]) {
        if (MODE == 2) {
          F::codes(raw[r], v);
          d[r] = F::scale(raw[r]);
          if (F::kMin) mn[r] = F::minv(raw[r]);
        } else {
          F::decode(raw[r], v, 0);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) v[i] = 0.0f;
      }
      unsigned P[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        P[i] = MODE == 2 ? mmq_h<__half>::pack(v[2 * i], v[2 * i + 1]) : mmq_h<__nv_bfloat16>::pack(v[2 * i], v[2 * i + 1]);
      mmq_quad_transpose(P, T[r], c);
    }

#pragma unroll
    for (int q = 0; q < 4; q++) { // run q of the step
      const unsigned a[4] = {T[0][q].x, T[1][q].x, T[0][q].y, T[1][q].y};
      float dq[2], mq[2];
      if (MODE == 2) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
          dq[r] = __shfl_sync(0xffffffffu, d[r], (lane & ~3) | q);
          mq[r] = F::kMin ? __shfl_sync(0xffffffffu, mn[r], (lane & ~3) | q) : 0.0f;
        }
      }
#pragma unroll
      for (int j = 0; j < NX; j++) {
        const float4 v = xv[j][q];
        if (MODE == 1) { // (BF16 x round trips exactly)
          const unsigned b[2] = {mmq_h<__nv_bfloat16>::pack(v.x, v.y), mmq_h<__nv_bfloat16>::pack(v.z, v.w)};
          mmq_h<__nv_bfloat16>::mma(acc[j], a, b);
        } else {
          const float f = xs[j];
          const float4 u = make_float4(v.x * f, v.y * f, v.z * f, v.w * f);
          const __half2 h0 = __floats2half2_rn(u.x, u.y), h1 = __floats2half2_rn(u.z, u.w);
          const float2 g0 = __half22float2(h0), g1 = __half22float2(h1);
          const __half2 l0 = __floats2half2_rn(u.x - g0.x, u.y - g0.y), l1 = __floats2half2_rn(u.z - g1.x, u.w - g1.y);
          const unsigned bh[2] = {*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1)};
          const unsigned bl[2] = {*reinterpret_cast<const unsigned *>(&l0), *reinterpret_cast<const unsigned *>(&l1)};
          float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          unsigned lq[2];
          mmq_h<__half>::mma(p, a, bh);
          mmq_mma_f16acc(lq, a, bl);
          const float2 e0 = __half22float2(*reinterpret_cast<const __half2 *>(&lq[0]));
          const float2 e1 = __half22float2(*reinterpret_cast<const __half2 *>(&lq[1]));
          acc[j][0] = fmaf(dq[0], p[0] + e0.x, acc[j][0]);
          acc[j][1] = fmaf(dq[0], p[1] + e0.y, acc[j][1]);
          acc[j][2] = fmaf(dq[1], p[2] + e1.x, acc[j][2]);
          acc[j][3] = fmaf(dq[1], p[3] + e1.y, acc[j][3]);
          if (F::kMin) {
            float sx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            unsigned sl[2];
            mmq_h<__half>::mma(sx, ones, bh);
            mmq_mma_f16acc(sl, ones, bl);
            const float2 t0 = __half22float2(*reinterpret_cast<const __half2 *>(&sl[0]));
            acc[j][0] -= mq[0] * (sx[0] + t0.x);
            acc[j][1] -= mq[0] * (sx[1] + t0.y);
            acc[j][2] -= mq[1] * (sx[0] + t0.x);
            acc[j][3] -= mq[1] * (sx[1] + t0.y);
          }
        }
      }
    }
  }

  // Sum the warps' K parts; accumulator i: weight row g (+ 8 for i >= 2),
  // x row 8j + 2c + i % 2.
#pragma unroll
  for (int j = 0; j < NX; j++)
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][j][i][lane] = acc[j][i];
  __syncthreads();
  for (int e = threadIdx.x; e < NX * 4 * 32; e += WARPS * 32) {
    const int j = e / 128, i = (e / 32) % 4, l = e % 32;
    float v = 0.0f;
#pragma unroll
    for (int wv = 0; wv < WARPS; wv++) v += red[wv][j][i][l];
    const int n = n0 + l / 4 + (i >= 2 ? 8 : 0), m = 8 * j + 2 * (l % 4) + (i & 1);
    if (n < N && m < M) mmq_out(out, ws, M, N, m, n, MODE == 2 ? v / rs[m] : v);
  }
}

#define MMQ_SR(NAME, F, XT, MODE, O, NX)                                                                           \
  extern "C" __global__ void __launch_bounds__(256)                                                                \
      NAME(const XT *x, const unsigned char *w, const float *s, const float *z, const float *rs, O *out,           \
           float *ws, int M, int N, int K, int G, long long rowBytes) {                                            \
    mmq_sr_body<F, XT, MODE, O, NX>(x, w, s, z, rs, out, ws, M, N, K, G, rowBytes);                                \
  }
#define MMQ_SR_NX(SFX, F, XT, MODE, O)                                                                             \
  MMQ_SR(mmq_sr_##SFX##_1, F, XT, MODE, O, 1)                                                                      \
  MMQ_SR(mmq_sr_##SFX##_2, F, XT, MODE, O, 2)
#define MMQ_SR_FMT(FN, F)                                                                                          \
  MMQ_SR_NX(FN##_bf16, F, float, 1, float)                                                                         \
  MMQ_SR_NX(FN##_s2, F, float, 2, float)
MMQ_SR_FMT(q4_0, FmtQ4_0)
MMQ_SR_FMT(q5_0, FmtQ5_0)
MMQ_SR_FMT(q8_0, FmtQ8_0)
MMQ_SR_FMT(q4_k, FmtQ4_K)
MMQ_SR_FMT(q5_k, FmtQ5_K)
MMQ_SR_FMT(q6_k, FmtQ6_K)
MMQ_SR_FMT(q4_1, FmtQ4_1)
MMQ_SR_FMT(q5_1, FmtQ5_1)
MMQ_SR_FMT(q2_k, FmtQ2_K)
MMQ_SR_FMT(q3_k, FmtQ3_K)
MMQ_SR_NX(int4_s2, FmtInt4, float, 2, float)
MMQ_SR_NX(int4_bf16x, FmtInt4, __nv_bfloat16, 1, __nv_bfloat16)

// out[i] = Σ_z ws[z][i] over the S split-K partials (in order), rounded
// once to the output type.
template <typename O> static __device__ __forceinline__ void mmq_splitk_sum(const float *ws, O *out, int S, long long MN) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < MN; i += (long long)gridDim.x * blockDim.x) {
    float v = ws[i];
    for (int z = 1; z < S; z++) v += ws[z * MN + i];
    mmq_put(out + i, v);
  }
}
extern "C" __global__ void mmq_splitk_sum_f32(const float *ws, float *out, int S, long long MN) {
  mmq_splitk_sum(ws, out, S, MN);
}
extern "C" __global__ void mmq_splitk_sum_bf16(const float *ws, __nv_bfloat16 *out, int S, long long MN) {
  mmq_splitk_sum(ws, out, S, MN);
}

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

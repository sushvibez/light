// SageAttention-style 8-bit attention (ops/attn8.go), head dim 128,
// non-causal self-attention, the body shared by attn8.cu (INT8 Q K^T,
// F16 P V: compute_75 and compute_80 builds) and attn8_sm89.cu (INT8
// Q K^T, FP8 E4M3 P V: compute_89).
//
// Before it runs, attn8.cu's attn8_quant has rewritten q, k and v in place
// (their BF16 buffers, the projections' (B, S, H, 128) layout): q and k as
// INT8 codes of one scale per token (k less its mean over the tokens,
// which no softmax row can see) in the first 128 bytes of each row's 256,
// v divided by one scale per channel, as F16 (the whole row) or as E4M3
// (the first 128 bytes). A block owns 16 * WARPS query rows of one
// batch-head and streams the keys in tiles of 64 through shared memory,
// FlashAttention-2 style (flash_attn_bf16.cu): S = Q K^T is an exact INT32
// tensor-core product, scaled to F32 by the two tokens' scales; the online
// softmax is F32; P V multiplies P rounded to F16 (or P * 448 to E4M3)
// with the scaled v, summed in F32 (the FP8 one per tile, then added, so
// the tensor cores' own sums never run long).
//
// sm_75 (Turing) has the INT8 m8n8k16 and F16 m16n8k8 products but not
// cp.async: there each m16n8k32 / m16n8k16 product is four / two of them
// (the fragments are the same registers) and tiles are copied by the
// threads, one at a time.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define A8_D 128
#define A8_BK 64                 // keys per tile
#define A8_LDK (A8_D + 16)       // bytes per INT8 key row in shared memory
#define A8_LDV (A8_D + 8)        // halves per F16 value row
#define A8_LDVT (A8_BK + 16)     // bytes per E4M3 channel row of the transposed value tile

// c (16x8 INT32) += a (16x32 INT8, row) b (32x8 INT8, col).
__device__ __forceinline__ void a8_mma_s8(int *c, const unsigned *a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  // Rows g (a0, a2) and g + 8 (a1, a3), k 0..15 (b0) and 16..31 (b1).
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c[0]), "+r"(c[1]) : "r"(a[2]), "r"(b1));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c[2]), "+r"(c[3]) : "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c[2]), "+r"(c[3]) : "r"(a[3]), "r"(b1));
#endif
}

// c (16x8 F32) += a (16x16 F16) b (16x8 F16).
__device__ __forceinline__ void a8_mma_f16(float *c, const unsigned *a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

#ifdef A8_FP8
// c (16x8 F32) += a (16x32 E4M3) b (32x8 E4M3): sm_89 and newer.
__device__ __forceinline__ void a8_mma_e4m3(float *c, const unsigned *a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four values as E4M3 codes (round to nearest even, saturating), x0 in the low byte.
__device__ __forceinline__ unsigned a8_e4m3x4(float x0, float x1, float x2, float x3) {
  unsigned r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n mov.b32 %0, {lo, hi};\n}\n"
      : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
#endif

__device__ __forceinline__ unsigned a8_h2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<unsigned *>(&v);
}

// 16 bytes from global to shared memory, zeros when !in.
__device__ __forceinline__ void a8_cp16(void *dst, const void *src, bool in) {
#if __CUDA_ARCH__ >= 800
  unsigned sa = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(src), "r"(in ? 16 : 0));
#else
  *reinterpret_cast<uint4 *>(dst) = in ? *reinterpret_cast<const uint4 *>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}
__device__ __forceinline__ void a8_commit() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void a8_wait() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void a8_ldm4t(unsigned *r, const __half *p) {
  unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

extern __shared__ __align__(16) unsigned char a8_smem[];

// The attention of one block. Q, K, V are the rewritten buffers (bytes);
// qs, ks (BH, Spad) the tokens' scales, vs (BH, 128) the channels'; O is F32
// (B, S, H, 128). sl2 is the softmax scale in log2 units. STAGES 2
// double-buffers the tiles (cp.async, sm_80+), 1 copies each in turn.
template <bool FP8, int WARPS, int STAGES>
__device__ __forceinline__ void a8_body(const unsigned char *Q, const unsigned char *K, const unsigned char *V,
                                        const float *qs, const float *ks, const float *vs, float *O,
                                        int S, int H, int Spad, float sl2) {
  constexpr int NT = WARPS * 32;
  constexpr int KB = A8_BK * A8_LDK;                                  // K tile bytes
  constexpr int VB = FP8 ? A8_D * A8_LDVT : A8_BK * A8_LDV * 2;      // V tile bytes
  constexpr int SB = KB + VB + A8_BK * 4;                             // a stage: K, V, key scales
  constexpr float PS = FP8 ? 448.f : 1.f;                             // P's scale before rounding

  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int g = lane / 4, t = lane % 4;
  const long ldb = (long)H * 256;                       // bytes from one token's row to the next
  const long base = ((long)b * S * H + h) * 256;         // this head's token 0
  const int q0 = blockIdx.x * (WARPS * 16) + warp * 16;
  const int r0 = q0 + g, r1 = q0 + g + 8;
  const float *kss = ks + (long)bh * Spad;

  auto stage = [&](int st, int k0) {
    unsigned char *sK = a8_smem + st * SB;
    for (int c = tid; c < A8_BK * 8; c += NT) {
      int r = c >> 3, off = (c & 7) * 16;
      bool in = k0 + r < S;
      a8_cp16(sK + r * A8_LDK + off, K + base + (long)(in ? k0 + r : 0) * ldb + off, in);
    }
    if (tid < 16) a8_cp16(sK + KB + VB + tid * 16, kss + k0 + tid * 4, true); // Spad is a multiple of 64
    if (!FP8) {
      unsigned char *sV = sK + KB;
      for (int c = tid; c < A8_BK * 16; c += NT) {
        int r = c >> 4, off = (c & 15) * 16;
        bool in = k0 + r < S;
        a8_cp16(sV + r * (A8_LDV * 2) + off, V + base + (long)(in ? k0 + r : 0) * ldb + off, in);
      }
    }
  };
  // E4M3 values reach the tile transposed (a channel's keys in a row) and,
  // within each 16 keys, in the order of the P fragments' bytes: position
  // 4u + i holds key 8 (i / 2) + 2u + i % 2 (the keys of thread u's scores
  // in two n-tiles). A unit is four keys (2u, 2u + 1, 2u + 8, 2u + 9 of a
  // 16) by four channels: loaded as four words, stored as four.
  constexpr int VU = FP8 ? 512 / NT : 1;
  unsigned vr[VU][4];
  auto vload = [&](int k0) {
    if (!FP8) return;
#pragma unroll
    for (int u = 0; u < VU; u++) {
      int unit = tid + u * NT, tq = unit & 3, hg = (unit >> 2) & 3, cq = ((unit >> 5) << 1) | ((unit >> 4) & 1);
      int key = k0 + 16 * hg + 2 * tq;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int kk = key + (i >> 1) * 8 + (i & 1);
        vr[u][i] = kk < S ? *reinterpret_cast<const unsigned *>(V + base + (long)kk * ldb + 4 * cq) : 0u;
      }
    }
  };
  auto vstore = [&](int st) {
    if (!FP8) return;
    unsigned char *sVt = a8_smem + st * SB + KB;
#pragma unroll
    for (int u = 0; u < VU; u++) {
      int unit = tid + u * NT, tq = unit & 3, hg = (unit >> 2) & 3, cq = ((unit >> 5) << 1) | ((unit >> 4) & 1);
      unsigned lo01 = __byte_perm(vr[u][0], vr[u][1], 0x5140), hi01 = __byte_perm(vr[u][0], vr[u][1], 0x7362);
      unsigned lo23 = __byte_perm(vr[u][2], vr[u][3], 0x5140), hi23 = __byte_perm(vr[u][2], vr[u][3], 0x7362);
      unsigned ch[4] = {__byte_perm(lo01, lo23, 0x5410), __byte_perm(lo01, lo23, 0x7632),
                        __byte_perm(hi01, hi23, 0x5410), __byte_perm(hi01, hi23, 0x7632)};
#pragma unroll
      for (int m = 0; m < 4; m++) *reinterpret_cast<unsigned *>(sVt + (4 * cq + m) * A8_LDVT + 16 * hg + 4 * tq) = ch[m];
    }
  };

  const int nT = (S + A8_BK - 1) / A8_BK;
  stage(0, 0);
  a8_commit();
  vload(0);
  vstore(0);

  // Q's A fragments for the four k-steps of 32 over the head, and the rows' scales.
  unsigned qa[4][4];
  float qsl[2];
  {
    const unsigned char *p0 = r0 < S ? Q + base + (long)r0 * ldb : nullptr;
    const unsigned char *p1 = r1 < S ? Q + base + (long)r1 * ldb : nullptr;
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      int c = kq * 32 + 4 * t;
      qa[kq][0] = p0 ? *reinterpret_cast<const unsigned *>(p0 + c) : 0u;
      qa[kq][1] = p1 ? *reinterpret_cast<const unsigned *>(p1 + c) : 0u;
      qa[kq][2] = p0 ? *reinterpret_cast<const unsigned *>(p0 + c + 16) : 0u;
      qa[kq][3] = p1 ? *reinterpret_cast<const unsigned *>(p1 + c + 16) : 0u;
    }
    qsl[0] = r0 < S ? qs[(long)bh * Spad + r0] * sl2 : 0.f;
    qsl[1] = r1 < S ? qs[(long)bh * Spad + r1] * sl2 : 0.f;
  }

  float acc[16][4];
#pragma unroll
  for (int n = 0; n < 16; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  const int lm = lane / 8, lr = lane % 8;

  for (int it = 0; it < nT; it++) {
    const int k0 = it * A8_BK;
    const int cur = STAGES == 2 ? (it & 1) : 0;
    if (STAGES == 2) {
      if (it + 1 < nT) {
        stage(cur ^ 1, k0 + A8_BK);
        vload(k0 + A8_BK);
      }
      a8_commit();
      a8_wait<1>();
    } else {
      if (it > 0) {
        stage(0, k0);
        vload(k0);
        vstore(0);
      }
      a8_commit();
      a8_wait<0>();
    }
    __syncthreads();
    const unsigned char *tK = a8_smem + cur * SB;
    const float *tks = reinterpret_cast<const float *>(tK + KB + VB);

    // S = Q K^T: 8 n-tiles of 8 keys, exact in INT32, then in log2 units.
    float s[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++) {
      int si[4] = {0, 0, 0, 0};
      const unsigned char *kr = tK + (n * 8 + g) * A8_LDK + 4 * t;
#pragma unroll
      for (int kq = 0; kq < 4; kq++)
        a8_mma_s8(si, qa[kq], *reinterpret_cast<const unsigned *>(kr + kq * 32), *reinterpret_cast<const unsigned *>(kr + kq * 32 + 16));
      float2 kv = *reinterpret_cast<const float2 *>(tks + n * 8 + 2 * t);
      s[n][0] = (float)si[0] * kv.x * qsl[0];
      s[n][1] = (float)si[1] * kv.y * qsl[0];
      s[n][2] = (float)si[2] * kv.x * qsl[1];
      s[n][3] = (float)si[3] * kv.y * qsl[1];
    }

    const bool full = k0 + A8_BK <= S;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      float mx = -INFINITY;
#pragma unroll
      for (int n = 0; n < 8; n++) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
          if (!full && k0 + n * 8 + 2 * t + e >= S) s[n][2 * hh + e] = -INFINITY;
          mx = fmaxf(mx, s[n][2 * hh + e]);
        }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      float nm = fmaxf(m[hh], mx); // finite: every tile has a key
      float al = exp2f(m[hh] - nm);
      m[hh] = nm;
      float rs = 0.f;
#pragma unroll
      for (int n = 0; n < 8; n++) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
          s[n][2 * hh + e] = exp2f(s[n][2 * hh + e] - nm);
          rs += s[n][2 * hh + e];
        }
      }
      rs += __shfl_xor_sync(0xffffffffu, rs, 1);
      rs += __shfl_xor_sync(0xffffffffu, rs, 2);
      l[hh] = l[hh] * al + rs;
#pragma unroll
      for (int n = 0; n < 16; n++) {
        acc[n][2 * hh] *= al;
        acc[n][2 * hh + 1] *= al;
      }
    }

    if (!FP8) {
      // O += P V, F16: P's k-step j (keys 16j..16j+15) is score tiles 2j, 2j + 1.
      unsigned pa[4][4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        pa[j][0] = a8_h2(s[2 * j][0], s[2 * j][1]);
        pa[j][1] = a8_h2(s[2 * j][2], s[2 * j][3]);
        pa[j][2] = a8_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
        pa[j][3] = a8_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
      }
      const __half *tV = reinterpret_cast<const __half *>(tK + KB);
#pragma unroll
      for (int n = 0; n < 16; n += 2) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          unsigned bv[4];
          a8_ldm4t(bv, tV + (16 * j + (lm & 1) * 8 + lr) * A8_LDV + n * 8 + (lm >> 1) * 8);
          a8_mma_f16(acc[n], pa[j], bv[0], bv[1]);
          a8_mma_f16(acc[n + 1], pa[j], bv[2], bv[3]);
        }
      }
    }
#ifdef A8_FP8
    if (FP8) {
      // O += P V, E4M3: k-step j (32 keys) takes score tiles 4j..4j+3 in the
      // transposed tile's key order; each tile's sum starts from 0.
      unsigned pa[2][4];
#pragma unroll
      for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          pa[j][hh] = a8_e4m3x4(s[4 * j][2 * hh] * PS, s[4 * j][2 * hh + 1] * PS, s[4 * j + 1][2 * hh] * PS, s[4 * j + 1][2 * hh + 1] * PS);
          pa[j][2 + hh] = a8_e4m3x4(s[4 * j + 2][2 * hh] * PS, s[4 * j + 2][2 * hh + 1] * PS, s[4 * j + 3][2 * hh] * PS,
                                    s[4 * j + 3][2 * hh + 1] * PS);
        }
      }
      const unsigned char *tVt = tK + KB;
#pragma unroll
      for (int n = 0; n < 16; n++) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned char *vr0 = tVt + (8 * n + g) * A8_LDVT + 4 * t;
#pragma unroll
        for (int j = 0; j < 2; j++)
          a8_mma_e4m3(c, pa[j], *reinterpret_cast<const unsigned *>(vr0 + 32 * j), *reinterpret_cast<const unsigned *>(vr0 + 32 * j + 16));
        acc[n][0] += c[0];
        acc[n][1] += c[1];
        acc[n][2] += c[2];
        acc[n][3] += c[3];
      }
    }
#endif
    if (STAGES == 2 && it + 1 < nT) vstore(cur ^ 1);
    __syncthreads();
  }

  // O = acc · vs / (l · PS).
  const float *vsh = vs + (long)bh * A8_D;
  float inv[2] = {l[0] > 0.f ? __frcp_rn(l[0] * PS) : 0.f, l[1] > 0.f ? __frcp_rn(l[1] * PS) : 0.f};
  const int rr[2] = {r0, r1};
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    if (rr[hh] >= S) continue;
    float *o = O + (((long)b * S + rr[hh]) * H + h) * A8_D;
#pragma unroll
    for (int n = 0; n < 16; n++) {
      int c = n * 8 + 2 * t;
      float2 v2 = *reinterpret_cast<const float2 *>(vsh + c);
      *reinterpret_cast<float2 *>(o + c) = make_float2(acc[n][2 * hh] * inv[hh] * v2.x, acc[n][2 * hh + 1] * inv[hh] * v2.y);
    }
  }
}

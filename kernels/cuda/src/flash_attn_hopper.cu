// flash_attn_bf16.cu's head-dim-128 BF16 kernel for Hopper (H100 / H200),
// whose tensor cores outrun the work around them: key tiles of 64 instead of
// 32 (half the barriers, softmax reductions and accumulator rescales per
// key), the queries in shared memory to free the registers that takes
// (dynamic, flashHopperSmem in kernels/cuda/flash_attn_bf16.go), and one
// branch a tile for the mask. At 37750 tokens x 56 heads on an H200: 144 ms,
// flash_attn_bf16_d128 169, torch 2.8's kernel 114-116. Measured slower: one
// m-tile a warp (8 x 16 or 4 x 16 rows), tiles of 128 keys. Loading a k-step's
// fragments before its products made no difference.
//
// Same arguments, layouts and arithmetic as flash_attn_bf16_d128; see there
// for the fragment layouts and the online softmax.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

typedef unsigned short fh_b16;

#define FH_D 128
#define FH_LD (FH_D + 8) // shared-memory row: 8 elements of padding against bank conflicts

__device__ __forceinline__ void fh_mma(float *c, const unsigned *a, unsigned b0, unsigned b1) {
  asm(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned fh_pack(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned *>(&v);
}

// Rows [row0, row0 + N) of a slab whose rows are ld apart, into shared
// memory; rows past S are zero-filled.
template <int N>
__device__ __forceinline__ void fh_stage(fh_b16 *dst, const fh_b16 *src, int row0, int S, long ld) {
  const int chunks = FH_D / 8;
  for (int c = threadIdx.x; c < N * chunks; c += blockDim.x) {
    const int r = c / chunks, k = (c % chunks) * 8;
    const bool in = row0 + r < S;
    const fh_b16 *g = src + (long)(in ? row0 + r : 0) * ld + k;
    const unsigned sa = (unsigned)__cvta_generic_to_shared(dst + r * FH_LD + k);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(g), "r"(in ? 16 : 0));
  }
}

__device__ __forceinline__ void fh_ldm(unsigned *r, const fh_b16 *p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void fh_ldmt(unsigned *r, const fh_b16 *p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// WARPS warps of MT x 16 query rows; key tiles of BK, double-buffered.
template <int MT, int WARPS, int BK>
__device__ __forceinline__ void fh_body(const fh_b16 *Q, const fh_b16 *K, const fh_b16 *V, float *O, int S, int Sk, int H,
                                        int seq_major, float scale, int causal) {
  extern __shared__ __align__(16) fh_b16 fh_smem[];
  constexpr int BQ = WARPS * 16 * MT;
  fh_b16 *sQ = fh_smem, *sKV = fh_smem + BQ * FH_LD; // then [stage][K, V][BK rows]
  const int bh = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, t = lane % 4, lm = lane / 8, lr = lane % 8;
  const long ld = seq_major ? (long)H * FH_D : FH_D;
  const long base = seq_major ? ((long)(bh / H) * S * H + bh % H) * FH_D : (long)bh * S * FH_D;
  const long kbase = seq_major ? ((long)(bh / H) * Sk * H + bh % H) * FH_D : (long)bh * Sk * FH_D;
  const int q0 = blockIdx.x * BQ, w0 = warp * 16 * MT;
  const int kEnd = causal ? min(Sk, q0 + BQ) : Sk;
  const int nTiles = (kEnd + BK - 1) / BK;
  auto buf = [&](int stage, int v) { return sKV + (2 * stage + v) * BK * FH_LD; };
  fh_stage<BQ>(sQ, Q + base, q0, S, ld);
  fh_stage<BK>(buf(0, 0), K + kbase, 0, Sk, ld);
  fh_stage<BK>(buf(0, 1), V + kbase, 0, Sk, ld);
  asm volatile("cp.async.commit_group;\n" ::);

  float acc[MT][FH_D / 8][4];
  float m[MT][2], l[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
#pragma unroll
    for (int n = 0; n < FH_D / 8; n++) acc[mt][n][0] = acc[mt][n][1] = acc[mt][n][2] = acc[mt][n][3] = 0.f;
    m[mt][0] = m[mt][1] = -INFINITY;
    l[mt][0] = l[mt][1] = 0.f;
  }
  const float sl2 = scale * 1.4426950408889634f;

  for (int it = 0; it < nTiles; it++) {
    const int k0 = it * BK, cur = it & 1;
    if (it + 1 < nTiles) {
      fh_stage<BK>(buf(cur ^ 1, 0), K + kbase, k0 + BK, Sk, ld);
      fh_stage<BK>(buf(cur ^ 1, 1), V + kbase, k0 + BK, Sk, ld);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 1;\n" ::);
    __syncthreads();
    const fh_b16 *tK = buf(cur, 0), *tV = buf(cur, 1);

    // S = Q K^T: a k-step's query fragments once per m-tile, against every
    // key n-tile (two to an ldmatrix).
    float s[MT][BK / 8][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int n = 0; n < BK / 8; n++) s[mt][n][0] = s[mt][n][1] = s[mt][n][2] = s[mt][n][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < FH_D / 16; ks++) {
      unsigned a[MT][4], b[BK / 16][4];
#pragma unroll
      for (int mt = 0; mt < MT; mt++) // matrices: rows 0-7, 8-15 of dims 0-7, then of dims 8-15
        fh_ldm(a[mt], sQ + (w0 + 16 * mt + (lm & 1) * 8 + lr) * FH_LD + ks * 16 + (lm >> 1) * 8);
#pragma unroll
      for (int n = 0; n < BK / 16; n++) {
        fh_ldm(b[n], tK + (16 * n + (lm >> 1) * 8 + lr) * FH_LD + ks * 16 + (lm & 1) * 8);
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          fh_mma(s[mt][2 * n], a[mt], b[n][0], b[n][1]);
          fh_mma(s[mt][2 * n + 1], a[mt], b[n][2], b[n][3]);
        }
      }
    }

    // Keys past Sk and, when causal, above the diagonal. One branch for the
    // tile: nearly every tile needs none of it.
    if (k0 + BK > Sk || (causal && k0 + BK - 1 > q0 + w0)) {
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int n = 0; n < BK / 8; n++)
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int key = k0 + n * 8 + t * 2 + (i & 1), row = q0 + w0 + 16 * mt + g + 8 * (i >> 1);
            if (key >= Sk || (causal && key > row)) s[mt][n][i] = -INFINITY;
          }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        float mx = -INFINITY;
#pragma unroll
        for (int n = 0; n < BK / 8; n++)
#pragma unroll
          for (int e = 0; e < 2; e++) mx = fmaxf(mx, s[mt][n][2 * h + e]);
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        const float nm = fmaxf(m[mt][h], mx * sl2);
        const float sub = nm == -INFINITY ? 0.f : nm;
        const float al = exp2f(m[mt][h] - sub);
        m[mt][h] = nm;
        float rs = 0.f;
#pragma unroll
        for (int n = 0; n < BK / 8; n++) {
#pragma unroll
          for (int e = 0; e < 2; e++) {
            s[mt][n][2 * h + e] = exp2f(fmaf(s[mt][n][2 * h + e], sl2, -sub));
            rs += s[mt][n][2 * h + e];
          }
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) rs += __shfl_xor_sync(0xffffffff, rs, o);
        l[mt][h] = l[mt][h] * al + rs;
#pragma unroll
        for (int n = 0; n < FH_D / 8; n++) {
          acc[mt][n][2 * h] *= al;
          acc[mt][n][2 * h + 1] *= al;
        }
      }
    }

    // O += P V.
#pragma unroll
    for (int j = 0; j < BK / 16; j++) {
      unsigned pa[MT][4], b[FH_D / 16][4];
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        pa[mt][0] = fh_pack(s[mt][2 * j][0], s[mt][2 * j][1]);
        pa[mt][1] = fh_pack(s[mt][2 * j][2], s[mt][2 * j][3]);
        pa[mt][2] = fh_pack(s[mt][2 * j + 1][0], s[mt][2 * j + 1][1]);
        pa[mt][3] = fh_pack(s[mt][2 * j + 1][2], s[mt][2 * j + 1][3]);
      }
#pragma unroll
      for (int n = 0; n < FH_D / 16; n++) {
        fh_ldmt(b[n], tV + (16 * j + (lm & 1) * 8 + lr) * FH_LD + n * 16 + (lm >> 1) * 8);
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          fh_mma(acc[mt][2 * n], pa[mt], b[n][0], b[n][1]);
          fh_mma(acc[mt][2 * n + 1], pa[mt], b[n][2], b[n][3]);
        }
      }
    }
    __syncthreads(); // the buffer is refilled after next
  }

  float *o = O + base;
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int row = q0 + w0 + 16 * mt + g + 8 * h;
      const float inv = l[mt][h] > 0.f ? 1.f / l[mt][h] : 0.f;
      if (row >= S) continue;
#pragma unroll
      for (int n = 0; n < FH_D / 8; n++)
        *reinterpret_cast<float2 *>(o + row * ld + n * 8 + t * 2) =
            make_float2(acc[mt][n][2 * h] * inv, acc[mt][n][2 * h + 1] * inv);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128)
flash_attn_hopper_d128(const fh_b16 *Q, const fh_b16 *K, const fh_b16 *V, float *O, int S, int Sk, int H, int seq_major,
                       float scale, int causal) {
  fh_body<2, 4, 64>(Q, K, V, O, S, Sk, H, seq_major, scale, causal);
}

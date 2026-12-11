// Qwen4's decode-step bookkeeping on the device (ops/qwen4_step.go): what the
// eager step computes on the host from the position, read here from device
// memory so that a step is the same launches at every position.
//
//   block_step         the indexer block that holds pos: its rows, first
//                      position and index, and the mask of the complete blocks
//   sparse_block_rows  the key / value rows of a sparse query's picked blocks
//                      and its own unfinished one, and its last position
//   ngram_embed_*      the hashed n-gram rows of the tokens at pos, from a
//                      token history on the device and a table in device or
//                      mapped host memory

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

extern "C" __global__ void block_step(const long long *pos, long long *rows, long long *start, long long *block,
                                      float *mask, int r, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const long long p = pos[0], b = p / r;
  if (i < r) rows[i] = b * r + i;
  if (i == 0) {
    start[0] = b * r;
    block[0] = b;
  }
  if (i < n) mask[i] = (long long)i < (p + 1) / r ? 0.f : -INFINITY;
}

extern "C" __global__ void sparse_block_rows(const long long *pick, const long long *pos, long long *rows,
                                             long long *last, int k, int r, int n, int heads) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const long long p = pos[0];
  if (i == 0) last[0] = (long long)k * r + (p + 1) % r - 1;
  if (i >= heads * (k + 1)) return;
  const int h = i / (k + 1), j = i % (k + 1);
  long long own = (p + 1) / r;
  if (own > n - 1) own = n - 1;
  rows[i] = (long long)h * n + (j < k ? pick[j] : own);
}

#define NG_MAX_IDS 1024

// A signed E4M3 byte as float, exactly (see nv_ue4m3 in nvfp4.cu).
__device__ __forceinline__ float ng_e4m3(unsigned int b) {
  const float v = __half2float(__ushort_as_half((unsigned short)((b & 0x7Fu) << 7))) * 256.0f;
  return (b & 0x80u) ? -v : v;
}

__device__ __forceinline__ void ng_store(float *y, long long i, float v) { y[i] = v; }
__device__ __forceinline__ void ng_store(__nv_bfloat16 *y, long long i, float v) { y[i] = __float2bfloat16_rn(v); }

// One block. consts: mult[size], primes[heads], starts[heads]; ptrs: each
// shard's address. The tokens are written to the history first, then every
// thread (token j, head h) mixes the n-grams up to its order (the same
// wrapping int64 arithmetic as the host), then the rows are gathered.
template <typename T>
__device__ void ngram_embed_t(long long *hist, const long long *tok, const long long *pos, int ntok,
                              const long long *consts, const unsigned long long *ptrs, int size, int perOrder,
                              long long eos, long long rowsPerShard, int dim, int fp8, float scale, T *out) {
  __shared__ long long ids[NG_MAX_IDS];
  const int heads = (size - 1) * perOrder;
  const long long *mult = consts, *primes = consts + size, *starts = consts + size + heads;
  for (int j = threadIdx.x; j < ntok; j += blockDim.x) hist[pos[j]] = tok[j];
  __syncthreads();
  for (int e = threadIdx.x; e < ntok * heads; e += blockDim.x) {
    const int j = e / heads, h = e % heads, order = h / perOrder + 1;
    const long long p = pos[j];
    unsigned long long mixed = (unsigned long long)hist[p] * (unsigned long long)mult[0];
    bool cut = false;
    for (int s = 1; s <= order; s++) {
      long long t = p - s >= 0 ? hist[p - s] : eos;
      cut = cut || t == eos;
      if (cut) t = eos;
      mixed ^= (unsigned long long)t * (unsigned long long)mult[s];
    }
    long long r = (long long)mixed % primes[h];
    if (r < 0) r += primes[h];
    ids[e] = r + starts[h];
  }
  __syncthreads();
  const long long total = (long long)ntok * heads * dim;
  for (long long e = threadIdx.x; e < total; e += blockDim.x) {
    const long long k = e / dim, i = e % dim, id = ids[k];
    const long long sh = id / rowsPerShard, row = id % rowsPerShard;
    float v;
    if (fp8) {
      const unsigned char *src = reinterpret_cast<const unsigned char *>(ptrs[sh]);
      v = __bfloat162float(__float2bfloat16_rn(ng_e4m3(src[row * dim + i]) * scale));
    } else {
      const unsigned short *src = reinterpret_cast<const unsigned short *>(ptrs[sh]);
      v = __uint_as_float((unsigned int)src[row * dim + i] << 16);
    }
    ng_store(out, e, v);
  }
}

extern "C" __global__ void ngram_embed_f32(long long *hist, const long long *tok, const long long *pos, int ntok,
                                           const long long *consts, const unsigned long long *ptrs, int size,
                                           int perOrder, long long eos, long long rowsPerShard, int dim, int fp8,
                                           float scale, float *out) {
  ngram_embed_t<float>(hist, tok, pos, ntok, consts, ptrs, size, perOrder, eos, rowsPerShard, dim, fp8, scale, out);
}

extern "C" __global__ void ngram_embed_bf16(long long *hist, const long long *tok, const long long *pos, int ntok,
                                            const long long *consts, const unsigned long long *ptrs, int size,
                                            int perOrder, long long eos, long long rowsPerShard, int dim, int fp8,
                                            float scale, __nv_bfloat16 *out) {
  ngram_embed_t<__nv_bfloat16>(hist, tok, pos, ntok, consts, ptrs, size, perOrder, eos, rowsPerShard, dim, fp8, scale,
                               out);
}

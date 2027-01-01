// SageAttention-style 8-bit attention with E4M3 P V (ops/attn8.go): INT8
// Q K^T, F32 softmax, P · 448 and v / vs as E4M3 on the FP8 tensor cores
// (attn8.cuh). Needs compute capability 8.9 (Ada) or newer: this module is
// compiled for compute_89 (scripts/nvrtc_ptx.py) and not for compute_75.
// q, k and v are rewritten first by attn8.cu's attn8_quant with fp8 set.
#define A8_FP8
#include "attn8.cuh"

// grid (ceil(S / 64), B * H), 128 threads (4 warps of 16 query rows);
// dynamic shared memory: two tiles, 39424 bytes.
extern "C" __global__ void __launch_bounds__(128) attn8_fp8(const unsigned char *Q, const unsigned char *K, const unsigned char *V,
                                                            const float *qs, const float *ks, const float *vs, float *O, int S,
                                                            int H, int Spad, float sl2) {
  a8_body<true, 4, 2>(Q, K, V, qs, ks, vs, O, S, H, Spad, sl2);
}

// Fused AdamW update (ops.AdamWUpdate): parameter, gradient and both
// moments contiguous F32, updated in place in one pass.
//
// Every operation uses an explicitly rounded intrinsic (__fmul_rn, ...), so
// the build's fast math neither approximates the division / square root nor
// contracts a multiply-add: each element goes through the same float32
// operations, in the same order, as the CPU fused path in training/adamw.go,
// and the results are bit-identical to it.

#include <cuda_runtime.h>

extern "C" __global__ void adamw_update_f32(float *p, const float *g, float *m, float *v, long long n,
                                            float b1, float b2, float omb1, float omb2, float bc1, float bc2,
                                            float eps, float lr, float decay, int wd) {
  long long stride = (long long)gridDim.x * blockDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    float gi = g[i];
    float mi = __fadd_rn(__fmul_rn(m[i], b1), __fmul_rn(gi, omb1));
    float vi = __fadd_rn(__fmul_rn(v[i], b2), __fmul_rn(__fmul_rn(gi, gi), omb2));
    m[i] = mi;
    v[i] = vi;
    float den = __fadd_rn(__fsqrt_rn(__fdiv_rn(vi, bc2)), eps);
    float step = __fdiv_rn(__fdiv_rn(mi, bc1), den);
    float pi = p[i];
    if (wd) pi = __fmul_rn(pi, decay);
    p[i] = __fsub_rn(pi, __fmul_rn(step, lr));
  }
}

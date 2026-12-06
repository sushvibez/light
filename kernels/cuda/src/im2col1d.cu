// ops.Im2Col1d: the columns of a 1-D convolution.
//
// x (C, L) contiguous -> out (k*C, n), out[j*C + c, t] = x[c, start + t + j*dil - pad]
// (0 outside [0, L)); one thread per output element.

extern "C" __global__ void im2col1d_f32(const float *x, float *out, int C, int L, int k, int dil, int pad,
                                        int start, int n) {
  long long total = (long long)k * C * n;
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  int t = (int)(i % n);
  long long r = i / n;  // j*C + c
  int c = (int)(r % C);
  int j = (int)(r / C);
  int p = start + j * dil - pad + t;
  out[i] = (p >= 0 && p < L) ? x[(long long)c * L + p] : 0.0f;
}

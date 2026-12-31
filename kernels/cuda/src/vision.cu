// Vision and video ops that had no CUDA kernel: PReLU, ReflectionPad2d and
// WarpBilinear (real-time nets), torchvision's roi_align (Faster / Mask R-CNN heads) and
// NATTEN-style 3-D neighbourhood attention (the LTX-2 diffusion decoder).
// F32; CUDA counterparts of kernels/cpu/realtime.go, roi_align.go and
// neighborhood_attn.go, which give the math and shapes.
//
// Built with scripts/nvrtc_ptx.py. Only fixed-width integer types in kernel
// parameters.

#include <cuda_runtime.h>

// prelu_f32: x viewed as (rows, inner) with row r in channel r % C; slope
// w[0] when shared, else w[r % C].
extern "C" __global__ void prelu_f32(const float *x, const float *w, float *out, unsigned long long n,
                                    unsigned long long C, unsigned long long inner, int shared) {
  const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  const float a = shared ? w[0] : w[(i / inner) % C];
  out[i] = v >= 0.f ? v : a * v;
}

static __device__ __forceinline__ long long reflect_index(long long i, long long n) {
  return i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i);
}

// reflection_pad2d_f32: (P, H, W) planes to (P, Ho, Wo), mode "reflect" (the
// edge is not repeated; pads are smaller than the axis).
extern "C" __global__ void reflection_pad2d_f32(const float *in, float *out, unsigned long long planes,
                                               long long H, long long W, long long Ho, long long Wo,
                                               long long left, long long top) {
  const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= planes * (unsigned long long)(Ho * Wo)) return;
  const long long x = (long long)(i % Wo), y = (long long)((i / Wo) % Ho), p = (long long)(i / (Wo * Ho));
  out[i] = in[(p * H + reflect_index(y - top, H)) * W + reflect_index(x - left, W)];
}

// warp_bilinear_f32: ops.WarpBilinear, one thread per output pixel (n, y, x)
// looping over the C channels. Samples (x + u, y + v) clamped to the image;
// the neighbours past the last row or column are weighted out. The products
// and sums are rounded one at a time (no FMA contraction) in the CPU kernel's
// order, so the result is the CPU's bit for bit.
extern "C" __global__ void warp_bilinear_f32(const float *in, const float *flow, float *out, long long N,
                                            long long C, long long H, long long W) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long hw = H * W;
  if (i >= N * hw) return;
  const long long n = i / hw, p = i % hw, y = p / W, x = p % W;
  const float u = flow[(n * 2) * hw + p], v = flow[(n * 2 + 1) * hw + p];
  const float ix = fminf(fmaxf(__fadd_rn((float)x, u), 0.f), (float)(W - 1));
  const float iy = fminf(fmaxf(__fadd_rn((float)y, v), 0.f), (float)(H - 1));
  const long long x0 = (long long)ix, y0 = (long long)iy;
  const float tx = __fsub_rn(ix, (float)x0), ty = __fsub_rn(iy, (float)y0);
  const bool hx = x0 + 1 < W, hy = y0 + 1 < H;
  const float sx = __fsub_rn(1.f, tx), sy = __fsub_rn(1.f, ty);
  const float w00 = __fmul_rn(sx, sy), w01 = __fmul_rn(tx, sy), w10 = __fmul_rn(sx, ty), w11 = __fmul_rn(tx, ty);
  const long long o00 = y0 * W + x0;
  for (long long c = 0; c < C; c++) {
    const float *q = in + (n * C + c) * hw;
    float acc = __fmul_rn(q[o00], w00);
    if (hx) acc = __fadd_rn(acc, __fmul_rn(q[o00 + 1], w01));
    if (hy) {
      acc = __fadd_rn(acc, __fmul_rn(q[o00 + W], w10));
      if (hx) acc = __fadd_rn(acc, __fmul_rn(q[o00 + W + 1], w11));
    }
    out[(n * C + c) * hw + p] = acc;
  }
}

// One bilinear sample of plane `in` (H, W), torchvision's pre_calc: zero
// outside [-1, H] x [-1, W], the point clamped into the image otherwise. The
// four corner terms add in the CPU kernel's order.
static __device__ __forceinline__ float roi_sample(const float *in, int H, int W, float y, float x) {
  if (y < -1.f || y > (float)H || x < -1.f || x > (float)W) return 0.f;
  y = fmaxf(y, 0.f);
  x = fmaxf(x, 0.f);
  int yl = (int)y, xl = (int)x, yh, xh;
  if (yl >= H - 1) {
    yl = yh = H - 1;
    y = (float)yl;
  } else {
    yh = yl + 1;
  }
  if (xl >= W - 1) {
    xl = xh = W - 1;
    x = (float)xl;
  } else {
    xh = xl + 1;
  }
  const float ly = y - (float)yl, lx = x - (float)xl, hy = 1.f - ly, hx = 1.f - lx;
  return hy * hx * in[yl * W + xl] + hy * lx * in[yl * W + xh] + ly * hx * in[yh * W + xl] + ly * lx * in[yh * W + xh];
}

// roi_align_f32: x (N, C, H, W), rois (K, 5) rows (batch, x1, y1, x2, y2),
// out (K, C, PH, PW); one thread per output element. sampling <= 0 takes
// ceil(roi size / bins) samples per bin.
extern "C" __global__ void roi_align_f32(const float *x, const float *rois, float *out, unsigned long long total,
                                        int C, int H, int W, int PH, int PW, float scale, int sampling,
                                        int aligned) {
  const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int pw = (int)(idx % PW), ph = (int)((idx / PW) % PH), c = (int)((idx / ((unsigned long long)PW * PH)) % C);
  const unsigned long long k = idx / ((unsigned long long)PW * PH * C);
  const float *roi = rois + 5 * k;
  const long long b = (long long)roi[0];
  const float offset = aligned ? 0.5f : 0.f;
  const float sw = roi[1] * scale - offset, sh = roi[2] * scale - offset;
  float rw = roi[3] * scale - offset - sw, rh = roi[4] * scale - offset - sh;
  if (!aligned) {
    rw = fmaxf(rw, 1.f);
    rh = fmaxf(rh, 1.f);
  }
  const float bh = rh / (float)PH, bw = rw / (float)PW;
  int gh = sampling, gw = sampling;
  if (sampling <= 0) {
    gh = (int)ceilf(rh / (float)PH);
    gw = (int)ceilf(rw / (float)PW);
  }
  const float count = (float)max(gh * gw, 1);
  const float *in = x + (b * C + c) * (long long)H * W;
  float v = 0.f;
  for (int iy = 0; iy < gh; iy++) {
    const float y = sh + (float)ph * bh + ((float)iy + 0.5f) * bh / (float)gh;
    for (int ix = 0; ix < gw; ix++) {
      const float xx = sw + (float)pw * bw + ((float)ix + 0.5f) * bw / (float)gw;
      v += roi_sample(in, H, W, y, xx);
    }
  }
  out[idx] = v / count;
}

// The window along one axis of length n for query position i: first
// position, count, stride (ops.NAWindow).
static __device__ __forceinline__ void na_window(int i, int n, int K, int dil, bool causal, int &start, int &count) {
  const int g = i % dil, ig = i / dil;
  if (causal) {
    const int s = ig + 1 > K ? ig + 1 - K : 0;
    start = g + s * dil;
    count = ig - s + 1;
    return;
  }
  const int ng = (n - g + dil - 1) / dil;
  int s = ig > K / 2 ? ig - K / 2 : 0;
  s = min(s, ng - K);
  start = g + s * dil;
  count = K;
}

// neighborhood_attn3d_f32: q, k, v, out (B, T, H, W, NH, D), D <= 128. One
// warp per (token, head): lane l holds dims l + 32 j of q and the output
// accumulator, the q . k dot product is a warp reduction, and the softmax
// over the window is online (running max and sum).
#define NA_DJ 4

extern "C" __global__ void __launch_bounds__(256) neighborhood_attn3d_f32(
    const float *q, const float *k, const float *v, float *out, unsigned long long n, int T, int H, int W, int NH,
    int D, int kt, int kh, int kw, int dt, int dh, int dw, int causal, float scale) {
  const unsigned long long idx = (unsigned long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (idx >= n) return; // whole warps leave together
  const int lane = threadIdx.x & 31;
  const int h = (int)(idx % NH);
  const unsigned long long r = idx / NH;
  const int x = (int)(r % W), y = (int)((r / W) % H), t = (int)((r / ((unsigned long long)W * H)) % T);
  const unsigned long long b = r / ((unsigned long long)W * H * T);
  int t0, tn, y0, yn, x0, xn;
  na_window(t, T, kt, dt, causal & 1, t0, tn);
  na_window(y, H, kh, dh, causal & 2, y0, yn);
  na_window(x, W, kw, dw, causal & 4, x0, xn);
  const unsigned long long tok = (unsigned long long)NH * D;
  const float *qp = q + r * tok + (unsigned long long)h * D;
  float qv[NA_DJ], acc[NA_DJ];
#pragma unroll
  for (int j = 0; j < NA_DJ; j++) {
    const int d = lane + 32 * j;
    qv[j] = d < D ? qp[d] : 0.f;
    acc[j] = 0.f;
  }
  float m = -3.0e38f, l = 0.f;
  for (int it = 0; it < tn; it++) {
    for (int iy = 0; iy < yn; iy++) {
      for (int ix = 0; ix < xn; ix++) {
        const unsigned long long kr =
            ((b * T + t0 + it * dt) * H + y0 + iy * dh) * (unsigned long long)W + x0 + ix * dw;
        const float *kp = k + kr * tok + (unsigned long long)h * D;
        const float *vp = v + kr * tok + (unsigned long long)h * D;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < NA_DJ; j++) {
          const int d = lane + 32 * j;
          if (d < D) s += qv[j] * kp[d];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        s *= scale;
        const float mn = fmaxf(m, s), corr = expf(m - mn), p = expf(s - mn);
        l = l * corr + p;
#pragma unroll
        for (int j = 0; j < NA_DJ; j++) {
          const int d = lane + 32 * j;
          acc[j] = acc[j] * corr + (d < D ? p * vp[d] : 0.f);
        }
        m = mn;
      }
    }
  }
  float *op = out + r * tok + (unsigned long long)h * D;
#pragma unroll
  for (int j = 0; j < NA_DJ; j++) {
    const int d = lane + 32 * j;
    if (d < D) op[d] = acc[j] / l;
  }
}

// The epilogue and stores shared by Light's F32 convolutions (conv3d.cu)
// and its 16-bit ones (conv16.cu), and the small-Cout kernel body (F32,
// and 16-bit in with F32 out; cuDNN's 16-bit RGB heads are faster for a
// 16-bit output). T is the input
// and weight type, O the output's (and the bias', slopes' and residual's);
// all arithmetic is F32 and a 16-bit output is rounded once, at the store.
// A file including this defines conv_f (T or O to float) and conv_put
// (store a float as O) for its 16-bit types first; the float ones are here.

#pragma once

static __device__ __forceinline__ float conv_f(float v) { return v; }
static __device__ __forceinline__ void conv_put(float *p, float v) { *p = v; }

template <typename O>
static __device__ __forceinline__ float conv_epi(float v, int co, const O *bias, const O *slope, int act, float alpha,
                                                int slopeShared) {
  if (bias) v = __fadd_rn(v, conv_f(bias[co]));
  switch (act) {
  case 1:
    v = v > 0.0f ? v : 0.0f;
    break;
  case 2:
    v = v > 0.0f ? v : __fmul_rn(alpha, v);
    break;
  case 3: {
    const float a = conv_f(slopeShared ? slope[0] : slope[co]);
    v = v >= 0.f ? v : __fmul_rn(a, v);
    break;
  }
  case 4:
    v = v / (1.0f + expf(-v));
    break;
  }
  return v;
}

// conv_store_shuffled writes output (n, co, p) of the conv grid (Ho x Wo
// pixels) to its pixel-shuffled place (N, Cout/r², Ho·r, Wo·r), the
// residual (on the conv grid, nearest-upsampled by r) added.
template <typename O>
static __device__ __noinline__ void conv_store_shuffled(O *out, const O *res, float v, long long n, int co,
                                                       long long p, int Cout, int Ho, int Wo, int r) {
  const int rr = r * r, Co = Cout / rr, c2 = co / rr, sub = co % rr, dy = sub / r, dx = sub % r;
  const long long oh = p / Wo, ow = p % Wo;
  const long long oi = ((n * Co + c2) * ((long long)Ho * r) + oh * r + dy) * ((long long)Wo * r) + ow * r + dx;
  if (res) v = __fadd_rn(v, conv_f(res[((n * Co + c2) * Ho + oh) * Wo + ow]));
  conv_put(&out[oi], v);
}

// conv_store writes output (n, co, p) of the conv grid (P = Do·Ho·Wo
// pixels; Ho, Wo used only for the shuffle) with the residual added.
template <typename O>
static __device__ __forceinline__ void conv_store(O *out, const O *res, float v, long long n, int co, long long p,
                                                 int Cout, long long P, int Ho, int Wo, int r) {
  if (r != 1) {
    conv_store_shuffled(out, res, v, n, co, p, Cout, Ho, Wo, r);
    return;
  }
  const long long oi = (n * Cout + co) * P + p;
  if (res) v = __fadd_rn(v, conv_f(res[oi]));
  conv_put(&out[oi], v);
}

// conv_out1 is one output's epilogue and store; out of line, as the 64
// inlined copies of a GEMM thread's outputs bloat the kernel.
template <typename O>
static __device__ __noinline__ void conv_out1(O *out, const O *res, const O *bias, const O *slope, int act,
                                             float alpha, int slopeShared, float v, long long n, int co, long long p,
                                             int Cout, long long P, int Ho, int Wo, int r) {
  conv_store(out, res, conv_epi(v, co, bias, slope, act, alpha, slopeShared), n, co, p, Cout, P, Ho, Wo, r);
}

// conv_smallc_body: a stride-1, dilation-1 convolution with at most 4 output
// channels (RGB heads: conv_out of a VAE decoder or an upscaler), where a
// GEMM tile would be mostly empty. A block computes a 32 x 32 tile of output
// pixels of one (n, od) plane, 4 consecutive rows a thread and all Cout
// channels; input channels go 4 at a time, their halo tiles (kH, kW <= 7;
// 3 x 3 compiled apart) and weights staged in shared memory as F32. Weights
// are read in (co, ci, kd, kh, kw) layout. Each output is one fmaf chain in
// (ci, kd, kh, kw) order, then the epilogue.
template <typename T, typename O, int KH, int KW>
static __device__ __forceinline__ void conv_smallc_body(
    const T *__restrict__ x, const T *__restrict__ w, const O *__restrict__ bias, const O *__restrict__ slope,
    const O *__restrict__ res, O *__restrict__ out, int Cin, int D, int H, int W, int Cout, int kD, int kH, int kW,
    int Do, int Ho, int Wo, int pD, int pH, int pW, int act, float alpha, int slopeShared) {
  constexpr int CI = 4, TH = 32 + 6, TW = 32 + 6;
  if (KH > 0) kH = KH, kW = KW;
  __shared__ float tile[CI][TH][TW];
  __shared__ __align__(16) float ws[CI][49][4];
  const int lx = threadIdx.x % 32, ly = threadIdx.x / 32;
  const int ow0 = blockIdx.x * 32, oh0 = blockIdx.y * 32;
  const int od = blockIdx.z % Do;
  const long long n = blockIdx.z / Do;
  const int th = 32 + kH - 1, tw = 32 + kW - 1;
  const long long HW = (long long)H * W;
  const int taps2 = kH * kW, taps = kD * taps2;
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int co = 0; co < 4; co++) acc[i][co] = 0.0f;
  for (int ci0 = 0; ci0 < Cin; ci0 += CI) {
    for (int kd = 0; kd < kD; kd++) {
      const int zd = od - pD + kd;
      if (zd < 0 || zd >= D) continue; // uniform over the block
      __syncthreads();
#pragma unroll
      for (int c = 0; c < CI; c++) {
        const int ci = ci0 + c;
        const T *plane = x + ((n * Cin + ci) * D + zd) * HW;
        for (int yy = ly; yy < th; yy += 8) {
          const int ih = oh0 - pH + yy;
          for (int xx = lx; xx < tw; xx += 32) {
            const int iw = ow0 - pW + xx;
            tile[c][yy][xx] = (ci < Cin && ih >= 0 && ih < H && iw >= 0 && iw < W)
                                  ? conv_f(__ldg(&plane[(long long)ih * W + iw]))
                                  : 0.0f;
          }
        }
      }
      for (int e = threadIdx.x; e < CI * 4 * taps2; e += 256) {
        const int c = e / (4 * taps2), co = (e / taps2) % 4, k = e % taps2, ci = ci0 + c;
        ws[c][k][co] =
            (ci < Cin && co < Cout) ? conv_f(__ldg(&w[((long long)co * Cin + ci) * taps + kd * taps2 + k])) : 0.0f;
      }
      __syncthreads();
      const int nc = min(CI, Cin - ci0);
      for (int c = 0; c < nc; c++) {
#pragma unroll
        for (int kh = 0; kh < (KH > 0 ? KH : 1); kh++) {
          for (int kh2 = 0; kh2 < (KH > 0 ? 1 : kH); kh2++) {
            const int khh = KH > 0 ? kh : kh2;
#pragma unroll
            for (int kw = 0; kw < (KW > 0 ? KW : 1); kw++) {
              for (int kw2 = 0; kw2 < (KW > 0 ? 1 : kW); kw2++) {
                const int kww = KW > 0 ? kw : kw2;
                const float4 wv = *reinterpret_cast<const float4 *>(&ws[c][khh * kW + kww][0]);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                  const float v = tile[c][4 * ly + i + khh][lx + kww];
                  acc[i][0] = fmaf(wv.x, v, acc[i][0]);
                  acc[i][1] = fmaf(wv.y, v, acc[i][1]);
                  acc[i][2] = fmaf(wv.z, v, acc[i][2]);
                  acc[i][3] = fmaf(wv.w, v, acc[i][3]);
                }
              }
            }
          }
        }
      }
    }
  }
  const int ow = ow0 + lx;
  if (ow >= Wo) return;
  const long long P = (long long)Do * Ho * Wo;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int oh = oh0 + 4 * ly + i;
    if (oh >= Ho) continue;
    const long long p = ((long long)od * Ho + oh) * Wo + ow;
#pragma unroll
    for (int co = 0; co < 4; co++)
      if (co < Cout)
        conv_store(out, res, conv_epi(acc[i][co], co, bias, slope, act, alpha, slopeShared), n, co, p, Cout, P, Ho, Wo,
                   1);
  }
}

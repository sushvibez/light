// conv2d as an implicit GEMM: out[n, co, oh, ow] = bias[co] +
// sum over k = (ci, kh, kw) of in[n, ci, ih, iw] · w[co, k], with
// ih = oh·sh - ph + kh·dh, iw = ow·sw - pw + kw·dw (zero outside).
// GEMM view: rows m = (n, oh, ow) (M = N·OH·OW), columns co (Cout), inner
// k (K = Cin·KH·KW). The A tile is gathered from the input on load (no
// im2col buffer); the B tile is the row-major (Cout, K) weight read
// transposed. One TILE x TILE output tile per threadgroup, groups = 1.
// Grid: (ceil(M / TILE), ceil(Cout / TILE)); thread lx walks m so the
// output stores along ow are coalesced.

#define TILE 16u
#define TS 17u

struct ConvParams {
    uint N, Cin, H, W;
    uint Cout, KH, KW, OH;
    uint OW, sh, sw, ph;
    uint pw, dh, dw, hasBias;
};

kernel void conv2d(device const float* in [[buffer(0)]],
                   device const float* w [[buffer(1)]],
                   device const float* bias [[buffer(2)]],
                   device float* out [[buffer(3)]],
                   constant ConvParams& p [[buffer(4)]],
                   uint3 g [[threadgroup_position_in_grid]],
                   uint3 l [[thread_position_in_threadgroup]]) {
    threadgroup float ta[TILE * TS]; // ta[k][m]
    threadgroup float tb[TILE * TS]; // tb[k][co]
    uint lx = l.x;
    uint ly = l.y;
    uint OHW = p.OH * p.OW;
    uint M = p.N * OHW;
    uint KK = p.KH * p.KW;
    uint K = p.Cin * KK;

    // This thread's output pixel (for the A gather and the store).
    uint m = g.x * TILE + lx;
    uint n = m / OHW;
    uint r = m % OHW;
    int ih0 = int((r / p.OW) * p.sh) - int(p.ph);
    int iw0 = int((r % p.OW) * p.sw) - int(p.pw);
    device const float* inN = in + ulong(n) * p.Cin * p.H * p.W;
    uint co = g.y * TILE + ly;      // output channel this thread stores
    uint coLoad = g.y * TILE + lx;  // weight row this thread loads

    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += TILE) {
        // A: thread (lx, ly) gathers in-value for m (lx) at k = k0 + ly.
        uint k = k0 + ly;
        float av = 0.0f;
        if (m < M && k < K) {
            uint ci = k / KK;
            uint kr = k % KK;
            int ih = ih0 + int((kr / p.KW) * p.dh);
            int iw = iw0 + int((kr % p.KW) * p.dw);
            if (ih >= 0 && iw >= 0 && ih < int(p.H) && iw < int(p.W)) {
                av = inN[(ci * p.H + uint(ih)) * p.W + uint(iw)];
            }
        }
        ta[ly * TS + lx] = av;
        // B: thread (lx, ly) loads w[coLoad, k0 + ly] into tb[ly][lx].
        tb[ly * TS + lx] = (coLoad < p.Cout && k < K) ? w[ulong(coLoad) * K + k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < TILE; t++) { acc += ta[t * TS + lx] * tb[t * TS + ly]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m < M && co < p.Cout) {
        if (p.hasBias != 0) { acc += bias[co]; }
        out[(ulong(n) * p.Cout + co) * OHW + r] = acc;
    }
}

// BF16 / F16 conv1d and conv2d: convnd.metal's direct conv1d and
// conv.metal's implicit-GEMM conv2d with the input and weight read
// through dtype code c and the bias through code bc (f16util.metal: a
// 16-bit conv2d may keep an F32 bias), f32 accumulation and one rounding
// of each output to code c. Library conv16b is common.metal +
// f16util.metal + this file.

struct Conv1dXParams {
    uint n;   // N·Cout·Lout
    uint Cin;
    uint L;
    uint Cout;
    uint kL;
    uint stride;
    uint pad;
    uint Lout;
    uint hasBias;
    uint c;
    uint bc;
    uint pad0;
};

kernel void conv1dx(device const uchar* in [[buffer(0)]],
                    device const uchar* w [[buffer(1)]],
                    device const uchar* bias [[buffer(2)]],
                    device uchar* out [[buffer(3)]],
                    constant Conv1dXParams& p [[buffer(4)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    uint c = p.c;
    uint o = i % p.Lout;
    uint co = (i / p.Lout) % p.Cout;
    uint n = i / p.Lout / p.Cout;
    int start = int(o * p.stride) - int(p.pad);
    uint k0 = uint(max(0, -start));
    uint k1 = uint(clamp(int(p.L) - start, 0, int(p.kL)));
    float acc = 0.0f;
    for (uint ci = 0; ci < p.Cin; ci++) {
        ulong x = (ulong(n) * p.Cin + ci) * p.L;
        ulong wr = (ulong(co) * p.Cin + ci) * p.kL;
        for (uint k = k0; k < k1; k++) { acc += ldx(in, x + ulong(start + int(k)), c) * ldx(w, wr + k, c); }
    }
    if (p.hasBias != 0) { acc += ldx(bias, co, p.bc); }
    stx(out, i, acc, c);
}

#define TILE 16u
#define TS 17u

struct Conv2dXParams {
    uint N, Cin, H, W;
    uint Cout, KH, KW, OH;
    uint OW, sh, sw, ph;
    uint pw, dh, dw, hasBias;
    uint c, bc, pad0, pad1;
};

// Grid (ceil(M / TILE), ceil(Cout / TILE)), TILE x TILE threads; rows m =
// (n, oh, ow), columns co, inner k = (ci, kh, kw), as conv.metal.
kernel void conv2dx(device const uchar* in [[buffer(0)]],
                    device const uchar* w [[buffer(1)]],
                    device const uchar* bias [[buffer(2)]],
                    device uchar* out [[buffer(3)]],
                    constant Conv2dXParams& p [[buffer(4)]],
                    uint3 g [[threadgroup_position_in_grid]],
                    uint3 l [[thread_position_in_threadgroup]]) {
    threadgroup float ta[TILE * TS]; // ta[k][m]
    threadgroup float tb[TILE * TS]; // tb[k][co]
    uint c = p.c;
    uint lx = l.x;
    uint ly = l.y;
    uint OHW = p.OH * p.OW;
    uint M = p.N * OHW;
    uint KK = p.KH * p.KW;
    uint K = p.Cin * KK;

    uint m = g.x * TILE + lx;
    uint n = m / OHW;
    uint r = m % OHW;
    int ih0 = int((r / p.OW) * p.sh) - int(p.ph);
    int iw0 = int((r % p.OW) * p.sw) - int(p.pw);
    ulong inN = ulong(n) * p.Cin * p.H * p.W;
    uint co = g.y * TILE + ly;
    uint coLoad = g.y * TILE + lx;

    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += TILE) {
        uint k = k0 + ly;
        float av = 0.0f;
        if (m < M && k < K) {
            uint ci = k / KK;
            uint kr = k % KK;
            int ih = ih0 + int((kr / p.KW) * p.dh);
            int iw = iw0 + int((kr % p.KW) * p.dw);
            if (ih >= 0 && iw >= 0 && ih < int(p.H) && iw < int(p.W)) {
                av = ldx(in, inN + (ulong(ci) * p.H + uint(ih)) * p.W + uint(iw), c);
            }
        }
        ta[ly * TS + lx] = av;
        tb[ly * TS + lx] = (coLoad < p.Cout && k < K) ? ldx(w, ulong(coLoad) * K + k, c) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < TILE; t++) { acc += ta[t * TS + lx] * tb[t * TS + ly]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m < M && co < p.Cout) {
        if (p.hasBias != 0) { acc += ldx(bias, co, p.bc); }
        stx(out, (ulong(n) * p.Cout + co) * OHW + r, acc, c);
    }
}

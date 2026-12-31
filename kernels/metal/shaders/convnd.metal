// conv1d, conv3d and the causal depthwise conv1d (direct kernels, ported
// from conv1d.wgsl, conv3d.wgsl and causal_conv1d.wgsl).

// Direct conv1d, one thread per output (n, co, o) (conv1d.wgsl):
// out[n, co, o] = bias[co] + sum_ci sum_k in[n, ci, o·stride - pad + k] · w[co, ci, k].
struct Conv1dParams {
    uint n;   // N·Cout·Lout
    uint Cin;
    uint L;
    uint Cout;
    uint kL;
    uint stride;
    uint pad;
    uint Lout;
    uint hasBias;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void conv1d(device const float* in [[buffer(0)]],
                   device const float* w [[buffer(1)]],
                   device const float* bias [[buffer(2)]],
                   device float* out [[buffer(3)]],
                   constant Conv1dParams& p [[buffer(4)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    uint o = i % p.Lout;
    uint co = (i / p.Lout) % p.Cout;
    uint n = i / p.Lout / p.Cout;
    int start = int(o * p.stride) - int(p.pad);
    // The taps inside the input: k in [k0, k1).
    uint k0 = uint(max(0, -start));
    uint k1 = uint(clamp(int(p.L) - start, 0, int(p.kL)));
    float acc = 0.0f;
    for (uint ci = 0; ci < p.Cin; ci++) {
        device const float* x = in + (ulong(n) * p.Cin + ci) * p.L;
        device const float* wr = w + (ulong(co) * p.Cin + ci) * p.kL;
        for (uint k = k0; k < k1; k++) { acc += x[start + int(k)] * wr[k]; }
    }
    if (p.hasBias != 0) { acc += bias[co]; }
    out[i] = acc;
}

// Direct conv3d (cross-correlation), one thread per output element
// (conv3d.wgsl), the kernel window clipped to the input once.
struct Conv3dParams {
    uint N, Cin, Cout, D;
    uint H, W, kD, kH;
    uint kW, sD, sH, sW;
    uint pD, pH, pW, Dout;
    uint Hout, Wout, hasBias, n;
};

kernel void conv3d(device const float* in [[buffer(0)]],
                   device const float* w [[buffer(1)]],
                   device const float* bias [[buffer(2)]],
                   device float* out [[buffer(3)]],
                   constant Conv3dParams& p [[buffer(4)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    uint ow = i % p.Wout;
    uint t1 = i / p.Wout;
    uint oh = t1 % p.Hout;
    uint t2 = t1 / p.Hout;
    uint od = t2 % p.Dout;
    uint t3 = t2 / p.Dout;
    uint oc = t3 % p.Cout;
    uint n = t3 / p.Cout;
    int z0 = int(od * p.sD) - int(p.pD);
    int y0 = int(oh * p.sH) - int(p.pH);
    int x0 = int(ow * p.sW) - int(p.pW);
    uint kd0 = uint(max(0, -z0));
    uint kd1 = uint(clamp(int(p.D) - z0, 0, int(p.kD)));
    uint kh0 = uint(max(0, -y0));
    uint kh1 = uint(clamp(int(p.H) - y0, 0, int(p.kH)));
    uint kw0 = uint(max(0, -x0));
    uint kw1 = uint(clamp(int(p.W) - x0, 0, int(p.kW)));
    ulong HW = ulong(p.H) * p.W;
    float sum = 0.0f;
    for (uint ic = 0; ic < p.Cin; ic++) {
        device const float* x = in + (ulong(n) * p.Cin + ic) * p.D * HW;
        device const float* wb = w + (ulong(oc) * p.Cin + ic) * p.kD * p.kH * p.kW;
        for (uint kd = kd0; kd < kd1; kd++) {
            device const float* plane = x + ulong(z0 + int(kd)) * HW;
            for (uint kh = kh0; kh < kh1; kh++) {
                device const float* row = plane + ulong(y0 + int(kh)) * p.W;
                device const float* wr = wb + (kd * p.kH + kh) * p.kW;
                for (uint kw = kw0; kw < kw1; kw++) { sum += row[x0 + int(kw)] * wr[kw]; }
            }
        }
    }
    if (p.hasBias != 0) { sum += bias[oc]; }
    out[i] = sum;
}

// Causal depthwise conv1d (Gated DeltaNet's short conv; causal_conv1d.wgsl):
// out[b, c, t] = sum_j w[c, j] · in(t - K + 1 + j), in() reading the K-1
// carried inputs (state) before t = 0, optional SiLU; the new state is the
// last K-1 inputs. One thread per (b, c) row. nst may alias st: each row
// reads its state before it writes it, at or after the index written.
struct CausalParams {
    uint rows;
    uint C;
    uint T;
    uint K;
    uint silu;
    uint pad0;
    uint pad1;
    uint pad2;
};

inline float causal_in(device const float* x, device const float* st, uint row, int i, uint T, uint P) {
    if (i < 0) { return st[ulong(row) * P + uint(int(P) + i)]; }
    return x[ulong(row) * T + uint(i)];
}

kernel void causal_conv1d(device const float* x [[buffer(0)]],
                          device const float* w [[buffer(1)]],
                          device const float* st [[buffer(2)]],
                          device float* nst [[buffer(3)]],
                          device float* out [[buffer(4)]],
                          constant CausalParams& p [[buffer(5)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) { return; }
    uint c = row % p.C;
    uint T = p.T;
    uint K = p.K;
    uint P = K - 1;
    for (uint t = 0; t < T; t++) {
        float acc = 0.0f;
        for (uint j = 0; j < K; j++) {
            acc += w[c * K + j] * causal_in(x, st, row, int(t) - int(P) + int(j), T, P);
        }
        if (p.silu != 0) { acc = acc / (1.0f + exp(-acc)); }
        out[ulong(row) * T + t] = acc;
    }
    for (uint i = 0; i < P; i++) {
        nst[ulong(row) * P + i] = causal_in(x, st, row, int(T) - int(P) + int(i), T, P);
    }
}

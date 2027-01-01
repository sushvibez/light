// BF16 / F16 GroupNorm: norm.metal's groupnorm with x, gamma and beta read
// through dtype code c (f16util.metal), the mean and variance in f32 and
// each output rounded once. One WG-thread threadgroup per (n, g): a
// contiguous block of M = (C/G)·H·W values whose element i is channel
// g·(C/G) + i / HW. Library gnorm16 is common.metal + f16util.metal +
// this file.

struct GNorm16Params {
    uint M;      // (C/G)·H·W
    uint rows;   // N·G
    float eps;
    uint HW;
    uint groups;
    uint c;
    uint pad0;
    uint pad1;
};

kernel void groupnorm16(device const uchar* in [[buffer(0)]],
                        device const uchar* gamma [[buffer(1)]],
                        device const uchar* beta [[buffer(2)]],
                        device uchar* out [[buffer(3)]],
                        constant GNorm16Params& p [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint c = p.c;
    uint M = p.M;
    uint HW = p.HW;
    ulong base = ulong(row) * M;
    uint c0 = (row % p.groups) * (M / HW);
    float s = 0.0f;
    for (uint i = tid; i < M; i += WG) { s += ldx(in, base + i, c); }
    float mean = tg_sum(sh, tid, s) / float(M);
    float v = 0.0f;
    for (uint i = tid; i < M; i += WG) {
        float d = ldx(in, base + i, c) - mean;
        v += d * d;
    }
    float inv = 1.0f / sqrt(tg_sum(sh, tid, v) / float(M) + p.eps);
    for (uint i = tid; i < M; i += WG) {
        uint ch = c0 + i / HW;
        stx(out, base + i, (ldx(in, base + i, c) - mean) * inv * ldx(gamma, ch, c) + ldx(beta, ch, c), c);
    }
}

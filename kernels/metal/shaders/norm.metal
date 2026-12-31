// RMSNorm and LayerNorm over the last axis, GroupNorm over (N, C, H, W):
// one WG-thread threadgroup per row / per (n, group), two-pass statistics
// (ported from rmsnorm.wgsl, layernorm.wgsl, groupnorm.wgsl).

struct NormParams {
    uint cols;  // groupnorm: M = (C/G)·H·W
    uint rows;  // groupnorm: N·G
    float eps;
    uint aux;   // groupnorm: H·W
    uint groups;
    uint pad0;
    uint pad1;
    uint pad2;
};

// y = x · rsqrt(mean(x²) + eps) · w
kernel void rmsnorm(device const float* in [[buffer(0)]],
                    device const float* w [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant NormParams& p [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint cols = p.cols;
    device const float* x = in + ulong(row) * cols;
    device float* y = out + ulong(row) * cols;
    float ss = 0.0f;
    for (uint i = tid; i < cols; i += WG) { ss += x[i] * x[i]; }
    ss = tg_sum(sh, tid, ss);
    float inv = 1.0f / sqrt(ss / float(cols) + p.eps);
    for (uint i = tid; i < cols; i += WG) { y[i] = x[i] * inv * w[i]; }
}

// y = (x - mean) / sqrt(var + eps) · gamma + beta
kernel void layernorm(device const float* in [[buffer(0)]],
                      device const float* gamma [[buffer(1)]],
                      device const float* beta [[buffer(2)]],
                      device float* out [[buffer(3)]],
                      constant NormParams& p [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint cols = p.cols;
    device const float* x = in + ulong(row) * cols;
    device float* y = out + ulong(row) * cols;
    float s = 0.0f;
    for (uint i = tid; i < cols; i += WG) { s += x[i]; }
    float mean = tg_sum(sh, tid, s) / float(cols);
    float v = 0.0f;
    for (uint i = tid; i < cols; i += WG) {
        float d = x[i] - mean;
        v += d * d;
    }
    float inv = 1.0f / sqrt(tg_sum(sh, tid, v) / float(cols) + p.eps);
    for (uint i = tid; i < cols; i += WG) { y[i] = (x[i] - mean) * inv * gamma[i] + beta[i]; }
}

// Each (n, g) is a contiguous block of M values; channel of element i is
// g·(C/G) + i / HW.
kernel void groupnorm(device const float* in [[buffer(0)]],
                      device const float* gamma [[buffer(1)]],
                      device const float* beta [[buffer(2)]],
                      device float* out [[buffer(3)]],
                      constant NormParams& p [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint M = p.cols;
    uint HW = p.aux;
    device const float* x = in + ulong(row) * M;
    device float* y = out + ulong(row) * M;
    uint c0 = (row % p.groups) * (M / HW);
    float s = 0.0f;
    for (uint i = tid; i < M; i += WG) { s += x[i]; }
    float mean = tg_sum(sh, tid, s) / float(M);
    float v = 0.0f;
    for (uint i = tid; i < M; i += WG) {
        float d = x[i] - mean;
        v += d * d;
    }
    float inv = 1.0f / sqrt(tg_sum(sh, tid, v) / float(M) + p.eps);
    for (uint i = tid; i < M; i += WG) {
        uint c = c0 + i / HW;
        y[i] = (x[i] - mean) * inv * gamma[c] + beta[c];
    }
}

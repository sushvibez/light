// Row reductions and softmax over the last (contiguous) axis of a
// [rows, cols] f32 matrix: one WG-thread threadgroup per row (ported from
// rowreduce.wgsl and softmax.wgsl).

struct RowParams {
    uint a;    // rowreduce: op; softmax: mode (0 softmax, 1 log-softmax)
    uint rows;
    uint cols;
    uint pad;
};

inline float red_identity(uint op) {
    switch (op) {
        case 2: return -INFINITY;
        case 3: return INFINITY;
        case 4: return 1.0f;
        default: return 0.0f;
    }
}

inline float red_combine(uint op, float x, float y) {
    switch (op) {
        case 2: return max(x, y);
        case 3: return min(x, y);
        case 4: return x * y;
        default: return x + y;
    }
}

// op: 0 sum 1 mean 2 max 3 min 4 prod
kernel void rowreduce(device const float* in [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant RowParams& p [[buffer(2)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint op = p.a;
    uint cols = p.cols;
    device const float* x = in + ulong(row) * cols;
    float acc = red_identity(op);
    for (uint i = tid; i < cols; i += WG) { acc = red_combine(op, acc, x[i]); }
    sh[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = WG / 2; s > 0; s >>= 1) {
        if (tid < s) { sh[tid] = red_combine(op, sh[tid], sh[tid + s]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float r = sh[0];
        if (op == 1) { r /= float(cols); }
        out[row] = r;
    }
}

kernel void softmax(device const float* in [[buffer(0)]],
                    device float* out [[buffer(1)]],
                    constant RowParams& p [[buffer(2)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint cols = p.cols;
    device const float* x = in + ulong(row) * cols;
    device float* y = out + ulong(row) * cols;
    float m = -INFINITY;
    for (uint i = tid; i < cols; i += WG) { m = max(m, x[i]); }
    m = tg_max(sh, tid, m);
    float s = 0.0f;
    for (uint i = tid; i < cols; i += WG) { s += exp(x[i] - m); }
    s = tg_sum(sh, tid, s);
    if (p.a == 0) {
        float inv = 1.0f / s;
        for (uint i = tid; i < cols; i += WG) { y[i] = exp(x[i] - m) * inv; }
    } else {
        float lse = m + log(s);
        for (uint i = tid; i < cols; i += WG) { y[i] = x[i] - lse; }
    }
}

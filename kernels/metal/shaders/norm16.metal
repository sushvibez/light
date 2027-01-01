// BF16 / F16 row kernels: RMSNorm, LayerNorm, RoPE, softmax / log-softmax
// and the row reductions, the f32 designs of norm.metal, rope.metal and
// reduce.metal on values widened to f32, each output rounded once (as the
// CPU's rmsnormBF16, ropeBF16CPU and viaF32 kernels). Library norm16 is
// common.metal + f16util.metal + this file. dt: 1 bf16, 2 f16.

struct Norm16Params {
    uint cols;
    uint rows;
    float eps;
    uint dt;
};

// y = x · rsqrt(mean(x²) + eps) · w; x, w, y all of dtype dt.
kernel void rmsnorm16(device const ushort* in [[buffer(0)]],
                      device const ushort* w [[buffer(1)]],
                      device ushort* out [[buffer(2)]],
                      constant Norm16Params& p [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint cols = p.cols;
    uint dt = p.dt;
    device const ushort* x = in + ulong(row) * cols;
    device ushort* y = out + ulong(row) * cols;
    float ss = 0.0f;
    for (uint i = tid; i < cols; i += WG) {
        float v = ld16(x[i], dt);
        ss += v * v;
    }
    ss = tg_sum(sh, tid, ss);
    float inv = 1.0f / sqrt(ss / float(cols) + p.eps);
    for (uint i = tid; i < cols; i += WG) { y[i] = st16(ld16(x[i], dt) * inv * ld16(w[i], dt), dt); }
}

// y = (x - mean) / sqrt(var + eps) · gamma + beta
kernel void layernorm16(device const ushort* in [[buffer(0)]],
                        device const ushort* gamma [[buffer(1)]],
                        device const ushort* beta [[buffer(2)]],
                        device ushort* out [[buffer(3)]],
                        constant Norm16Params& p [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint cols = p.cols;
    uint dt = p.dt;
    device const ushort* x = in + ulong(row) * cols;
    device ushort* y = out + ulong(row) * cols;
    float s = 0.0f;
    for (uint i = tid; i < cols; i += WG) { s += ld16(x[i], dt); }
    float mean = tg_sum(sh, tid, s) / float(cols);
    float v = 0.0f;
    for (uint i = tid; i < cols; i += WG) {
        float d = ld16(x[i], dt) - mean;
        v += d * d;
    }
    float inv = 1.0f / sqrt(tg_sum(sh, tid, v) / float(cols) + p.eps);
    for (uint i = tid; i < cols; i += WG) {
        y[i] = st16((ld16(x[i], dt) - mean) * inv * ld16(gamma[i], dt) + ld16(beta[i], dt), dt);
    }
}

// Rotary embedding on contiguous (..., seq, headDim), as rope.metal: one
// thread per (row, i < headDim/2); mode 0 rotate-half, 1 interleaved.
struct Rope16Params {
    uint hd;
    uint seq;
    uint rows;
    uint mode;
    uint dt;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void rope16(device const ushort* x [[buffer(0)]],
                   device const int* pos [[buffer(1)]],
                   device const float* invf [[buffer(2)]],
                   device ushort* out [[buffer(3)]],
                   constant Rope16Params& p [[buffer(4)]],
                   uint idx [[thread_position_in_grid]]) {
    uint half_ = p.hd / 2;
    if (idx >= p.rows * half_) { return; }
    uint row = idx / half_;
    uint i = idx % half_;
    float theta = float(pos[(row % p.seq) * 2]) * invf[i];
    float c = cos(theta);
    float s = sin(theta);
    uint a = row * p.hd + i;
    uint b = a + half_;
    if (p.mode == 1) {
        a = row * p.hd + 2 * i;
        b = a + 1;
    }
    float x0 = ld16(x[a], p.dt);
    float x1 = ld16(x[b], p.dt);
    out[a] = st16(x0 * c - x1 * s, p.dt);
    out[b] = st16(x0 * s + x1 * c, p.dt);
}

struct Row16Params {
    uint a; // rowreduce16: op; softmax16: mode (0 softmax, 1 log-softmax)
    uint rows;
    uint cols;
    uint dt;
};

kernel void softmax16(device const ushort* in [[buffer(0)]],
                      device ushort* out [[buffer(1)]],
                      constant Row16Params& p [[buffer(2)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint cols = p.cols;
    uint dt = p.dt;
    device const ushort* x = in + ulong(row) * cols;
    device ushort* y = out + ulong(row) * cols;
    float m = -INFINITY;
    for (uint i = tid; i < cols; i += WG) { m = max(m, ld16(x[i], dt)); }
    m = tg_max(sh, tid, m);
    float s = 0.0f;
    for (uint i = tid; i < cols; i += WG) { s += exp(ld16(x[i], dt) - m); }
    s = tg_sum(sh, tid, s);
    if (p.a == 0) {
        float inv = 1.0f / s;
        for (uint i = tid; i < cols; i += WG) { y[i] = st16(exp(ld16(x[i], dt) - m) * inv, dt); }
    } else {
        float lse = m + log(s);
        for (uint i = tid; i < cols; i += WG) { y[i] = st16(ld16(x[i], dt) - lse, dt); }
    }
}

inline float red16_identity(uint op) {
    switch (op) {
        case 2: return -INFINITY;
        case 3: return INFINITY;
        case 4: return 1.0f;
        default: return 0.0f;
    }
}

inline float red16_combine(uint op, float x, float y) {
    switch (op) {
        case 2: return max(x, y);
        case 3: return min(x, y);
        case 4: return x * y;
        default: return x + y;
    }
}

// op: 0 sum 1 mean 2 max 3 min 4 prod, accumulated in f32.
kernel void rowreduce16(device const ushort* in [[buffer(0)]],
                        device ushort* out [[buffer(1)]],
                        constant Row16Params& p [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    if (row >= p.rows) { return; }
    uint op = p.a;
    uint cols = p.cols;
    device const ushort* x = in + ulong(row) * cols;
    float acc = red16_identity(op);
    for (uint i = tid; i < cols; i += WG) { acc = red16_combine(op, acc, ld16(x[i], p.dt)); }
    sh[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = WG / 2; s > 0; s >>= 1) {
        if (tid < s) { sh[tid] = red16_combine(op, sh[tid], sh[tid + s]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float r = sh[0];
        if (op == 1) { r /= float(cols); }
        out[row] = st16(r, p.dt);
    }
}

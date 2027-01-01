// Mamba-2 mixer kernels (Nemotron-H), F32: Metal counterparts of
// kernels/cpu/mamba2.go (see ops/mamba2.go for the math and shapes). The
// input projection proj is read in place, rows of W values
//   [ gate: H*P | conv input: H*P + 2*G*N | dt: H ]
// (the op casts a BF16 projection to F32 before it gets here).

struct Mamba2ConvParams {
    uint B;
    uint T;
    uint C;    // conv channels (ConvDim)
    uint W;    // proj row width
    uint K;    // kernel size
    uint off;  // first conv channel of proj
    uint seg;  // tokens a thread walks
    uint segs; // ceil(T / seg), T > 0
};

// mamba2_conv: the causal depthwise convolution with bias and SiLU,
// channels last:
//   out[b, t, c] = silu(bias[c] + sum_j w[c, j] x[b, t - K + 1 + j, c])
// where inputs before t = 0 come from st (B, C, K-1), and fin (B, C, K-1)
// receives the last K-1 inputs. One thread per (b, segment, c) walks seg
// tokens in order, the sum in the CPU kernel's order (bias, then j = 0 ..
// K-1). The thread of the last segment writes the channel's state,
// ascending, after its outputs: fin may alias st when there is one segment
// (the launcher makes sure of that).
kernel void mamba2_conv(device const float* proj [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device const float* bias [[buffer(2)]],
                        device const float* st [[buffer(3)]],
                        device float* fin [[buffer(4)]],
                        device float* out [[buffer(5)]],
                        constant Mamba2ConvParams& p [[buffer(6)]],
                        uint idx [[thread_position_in_grid]]) {
    uint C = p.C;
    uint K = p.K;
    uint P = K - 1;
    if (idx >= p.B * p.segs * C) { return; }
    uint c = idx % C;
    uint rest = idx / C;
    uint b = rest / p.segs;
    uint s = rest % p.segs;
    uint T = p.T;
    uint t0 = s * p.seg;
    uint t1 = min(T, t0 + p.seg);
    ulong row0 = ulong(b) * T;
    ulong col = ulong(p.off) + c;
    ulong sp = (ulong(b) * C + c) * P;
    float bc = bias[c];
    for (uint t = t0; t < t1; t++) {
        float y = bc;
        for (uint j = 0; j < K; j++) {
            int i = int(t) - int(P) + int(j);
            float x = i < 0 ? st[sp + ulong(int(P) + i)] : proj[(row0 + ulong(i)) * p.W + col];
            y += w[ulong(c) * K + j] * x;
        }
        out[(row0 + t) * C + c] = y / (1.0f + exp(-y));
    }
    if (s == p.segs - 1) {
        for (uint i = 0; i < P; i++) { // ascending: an aliased state is read before it is written
            int src = int(T) - int(P) + int(i);
            fin[sp + i] = src < 0 ? st[sp + ulong(int(P) + src)] : proj[(row0 + ulong(src)) * p.W + col];
        }
    }
}

struct Mamba2ScanParams {
    uint T;
    uint H;
    uint P; // head dim
    uint G;
    uint N; // state size, <= M2_NMAX
    uint W;
    uint pad0;
    uint pad1;
};

#define M2_NMAX 128u
#define M2_CH 16u

// softplus(x) as torch (linear past 20), with log1p(e) = log(u) e / (u - 1),
// u = 1 + e, which is accurate where 1 + e rounds (MSL has no log1p).
inline float m2_softplus(float x) {
    if (x > 20.0f) { return x; }
    float e = exp(x);
    float u = 1.0f + e;
    if (u == 1.0f) { return e; }
    return log(u) * (e / (u - 1.0f));
}

// mamba2_scan: the selective state space recurrence. Per batch row and
// head, with the state S (P, N) and the head's group's B_t, C_t (N):
//   dt_t = softplus(dt + dt_bias),  a_t = exp(neg_a dt_t)
//   S <- a_t S + (dt_t x_t) B_t^T
//   y_t = S C_t + D x_t
// One threadgroup per (b, h); thread p owns row p of S in registers
// (N <= 128) and walks the tokens in order, so the result does not depend
// on where the sequence is cut. M2_CH tokens' B, C, dt and a are staged in
// threadgroup memory at a time. fin may alias st (each thread reads its row
// before the scan and writes it after).
kernel void mamba2_scan(device const float* xbc [[buffer(0)]],
                        device const float* proj [[buffer(1)]],
                        device const float* dt_bias [[buffer(2)]],
                        device const float* neg_a [[buffer(3)]],
                        device const float* D [[buffer(4)]],
                        device const float* st [[buffer(5)]],
                        device float* fin [[buffer(6)]],
                        device float* out [[buffer(7)]],
                        constant Mamba2ScanParams& p [[buffer(8)]],
                        uint bh [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint nth [[threads_per_threadgroup]]) {
    threadgroup float bs[M2_CH * M2_NMAX];
    threadgroup float cs[M2_CH * M2_NMAX];
    threadgroup float dts[M2_CH];
    threadgroup float as_[M2_CH];
    uint T = p.T;
    uint H = p.H;
    uint P = p.P;
    uint G = p.G;
    uint N = p.N;
    uint b = bh / H;
    uint h = bh % H;
    uint g = h / (H / G);
    uint inner = H * P;
    uint C = inner + 2 * G * N;
    bool live = tid < P;
    ulong sBase = (ulong(bh) * P + tid) * N;
    float S[M2_NMAX];
    for (uint n = 0; n < N; n++) { S[n] = live ? st[sBase + n] : 0.0f; }
    float dh = D[h];
    for (uint t0 = 0; t0 < T; t0 += M2_CH) {
        uint nt = min(M2_CH, T - t0);
        ulong row0 = ulong(b) * T + t0;
        for (uint i = tid; i < nt * N; i += nth) {
            ulong r = (row0 + i / N) * C + inner + g * N + i % N;
            bs[i] = xbc[r];
            cs[i] = xbc[r + G * N];
        }
        for (uint i = tid; i < nt; i += nth) {
            float dt = m2_softplus(proj[(row0 + i) * p.W + inner + C + h] + dt_bias[h]);
            dts[i] = dt;
            as_[i] = exp(neg_a[h] * dt);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            for (uint i = 0; i < nt; i++) {
                float a = as_[i];
                float xp = xbc[(row0 + i) * C + h * P + tid];
                float u = dts[i] * xp;
                float y = 0.0f;
                for (uint n = 0; n < N; n++) {
                    float s = S[n] * a;
                    s += u * bs[i * N + n];
                    S[n] = s;
                    y += s * cs[i * N + n];
                }
                out[(row0 + i) * inner + h * P + tid] = y + dh * xp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // the next tokens overwrite the stage
    }
    if (live) {
        for (uint n = 0; n < N; n++) { fin[sBase + n] = S[n]; }
    }
}

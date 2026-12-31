// Gated delta rule, recurrent form (transformers'
// torch_recurrent_gated_delta_rule; gated_delta.wgsl): per (batch, head) a
// state S (dk x dv); for each token t
//   S <- exp(g_t) S;  delta = beta_t (v_t - S^T k_t);  S <- S + k_t (x) delta;  o_t = S^T q_t
// with q scaled by 1/sqrt(dk) and q, k optionally L2-normalised. One
// 128-thread threadgroup per (b, h); thread j owns column j of S in
// registers (dk, dv <= 128); the token's q and k are staged in threadgroup
// memory. fin may alias st (each thread reads its column before writing).

struct DeltaParams {
    uint T;
    uint H;
    uint dk;
    uint dv;
    uint l2;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void gated_delta(device const float* q [[buffer(0)]],
                        device const float* k [[buffer(1)]],
                        device const float* v [[buffer(2)]],
                        device const float* g [[buffer(3)]],
                        device const float* beta [[buffer(4)]],
                        device const float* st [[buffer(5)]],
                        device float* fin [[buffer(6)]],
                        device float* out [[buffer(7)]],
                        constant DeltaParams& p [[buffer(8)]],
                        uint bh [[threadgroup_position_in_grid]],
                        uint j [[thread_position_in_threadgroup]]) {
    threadgroup float qs[128];
    threadgroup float ks[128];
    threadgroup float scale[2];
    uint T = p.T;
    uint H = p.H;
    uint dk = p.dk;
    uint dv = p.dv;
    uint b = bh / H;
    uint h = bh % H;
    bool live = j < dv;
    ulong sBase = ulong(bh) * dk * dv;
    float S[128];
    for (uint i = 0; i < dk; i++) { S[i] = live ? st[sBase + i * dv + j] : 0.0f; }
    for (uint t = 0; t < T; t++) {
        ulong gi = (ulong(b) * T + t) * H + h;
        ulong qk = gi * dk;
        if (j < dk) {
            qs[j] = q[qk + j];
            ks[j] = k[qk + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0) {
            float qq = 0.0f;
            float kk = 0.0f;
            for (uint i = 0; i < dk; i++) {
                qq += qs[i] * qs[i];
                kk += ks[i] * ks[i];
            }
            float sq = 1.0f / sqrt(float(dk));
            float sk = 1.0f;
            if (p.l2 != 0) {
                sq = sq / sqrt(qq + 1e-6f);
                sk = 1.0f / sqrt(kk + 1e-6f);
            }
            scale[0] = sq;
            scale[1] = sk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            float decay = exp(g[gi]);
            float bt = beta[gi];
            float sq = scale[0];
            float sk = scale[1];
            float mem = 0.0f;
            for (uint i = 0; i < dk; i++) {
                S[i] = S[i] * decay;
                mem += S[i] * ks[i] * sk;
            }
            float delta = (v[gi * dv + j] - mem) * bt;
            float o = 0.0f;
            for (uint i = 0; i < dk; i++) {
                S[i] += ks[i] * sk * delta;
                o += S[i] * qs[i] * sq;
            }
            out[gi * dv + j] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // qs / ks are rewritten next token
    }
    if (live) {
        for (uint i = 0; i < dk; i++) { fin[sBase + i * dv + j] = S[i]; }
    }
}

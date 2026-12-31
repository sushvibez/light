// Scaled dot-product attention, one query row per threadgroup with an
// online softmax over tiles of AT keys (the score matrix never exists):
// ops.FlashAttention on q, k, v (BH, S, D), causal or not. Each of the AT
// threads owns output dims lid, lid + AT, ... (D <= MAXD).
// (Ported from flash_attn.wgsl.)

#define AT 64u
#define MAXD 512u
#define NEG (-3.0e38f) // finite: no inf - inf NaN in the rescale

struct AttnParams {
    uint D;
    uint S;       // query rows per (b, h)
    uint kvRows;  // key rows per (b, h)
    uint nKeys;   // keys attended (non-causal)
    uint causal;
    uint rows;    // BH · S
    float scale;
    uint pad;
};

kernel void flash_attn(device const float* q [[buffer(0)]],
                       device const float* k [[buffer(1)]],
                       device const float* v [[buffer(2)]],
                       device float* out [[buffer(3)]],
                       constant AttnParams& p [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float qs[MAXD];
    threadgroup float sc[AT];
    if (row >= p.rows) { return; } // uniform per threadgroup
    uint D = p.D;
    uint bh = row / p.S;
    uint i = row % p.S;
    device const float* qr = q + ulong(row) * D;
    for (uint d = lid; d < D; d += AT) { qs[d] = qr[d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* kb = k + ulong(bh) * p.kvRows * D;
    device const float* vb = v + ulong(bh) * p.kvRows * D;
    uint jMax = p.causal != 0 ? min(i + 1, p.nKeys) : p.nKeys;

    float acc[MAXD / AT];
    for (uint c = 0; c < MAXD / AT; c++) { acc[c] = 0.0f; }
    float m = NEG;
    float l = 0.0f;

    for (uint j0 = 0; j0 < jMax; j0 += AT) {
        uint j = j0 + lid;
        float s = NEG;
        if (j < jMax) {
            device const float* kr = kb + ulong(j) * D;
            float dot = 0.0f;
            for (uint d = 0; d < D; d++) { dot += qs[d] * kr[d]; }
            s = dot * p.scale;
        }
        sc[lid] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nt = min(AT, jMax - j0);
        float mt = NEG;
        for (uint t = 0; t < nt; t++) { mt = max(mt, sc[t]); }
        float mNew = max(m, mt);
        float corr = exp(m - mNew); // underflows to 0 on the first tile
        threadgroup_barrier(mem_flags::mem_threadgroup); // all have read sc
        sc[lid] = lid < nt ? exp(s - mNew) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lt = 0.0f;
        for (uint t = 0; t < nt; t++) { lt += sc[t]; }
        l = l * corr + lt;
        uint c = 0;
        for (uint d = lid; d < D; d += AT) {
            float a = acc[c] * corr;
            for (uint t = 0; t < nt; t++) { a += sc[t] * vb[ulong(j0 + t) * D + d]; }
            acc[c] = a;
            c++;
        }
        m = mNew;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = l > 0.0f ? 1.0f / l : 0.0f;
    device float* o = out + ulong(row) * D;
    uint c = 0;
    for (uint d = lid; d < D; d += AT) {
        o[d] = acc[c] * inv;
        c++;
    }
}

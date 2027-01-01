// BF16 / F16 flash attention (ops' flash_attention_bf16): attention.metal's
// kernel with q, k and v read through dtype code c (f16util.metal) and
// the output stored at code oc (F32 for BF16 inputs, F16 for F16 ones, as
// the CUDA kernels). Scores, the online softmax and the value sums are in
// f32, so the result is the F32 attention of the widened inputs (the
// CPU's semantics: BF16 / F16 widen to F32 exactly), rounded once.
//
// Layouts: head-major q (BH, S, D), k and v (BH, Sk, D); or seq-major q
// (B, S, H, D), k and v (B, Sk, H, D). Causal: query i sees the keys up
// to prior + i (prior: keys cached in front of the queries' own). One
// threadgroup per query row; each of the AT threads owns output dims
// lid, lid + AT, ... (D <= MAXD). Library attn16 is common.metal +
// f16util.metal + this file.

#define AT 64u
#define MAXD 512u
#define NEG (-3.0e38f) // finite: no inf - inf NaN in the rescale

struct Attn16Params {
    uint D;
    uint S;        // query rows per (b, h)
    uint Sk;       // key rows per (b, h)
    uint H;        // heads (seq-major; 1 head-major)
    uint seqMajor;
    uint causal;
    uint prior;
    uint rows;     // query rows in all: BH · S
    float scale;
    uint c;        // q, k, v dtype code
    uint oc;       // output dtype code
    uint pad0;
};

kernel void flash_attn16(device const uchar* q [[buffer(0)]],
                         device const uchar* k [[buffer(1)]],
                         device const uchar* v [[buffer(2)]],
                         device uchar* out [[buffer(3)]],
                         constant Attn16Params& p [[buffer(4)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float qs[MAXD];
    threadgroup float sc[AT];
    if (row >= p.rows) { return; } // uniform per threadgroup
    uint D = p.D;
    uint c = p.c;
    // Query i of (b, h); its keys start at kb with a row stride of ks.
    uint i;
    ulong kb;
    ulong ks;
    if (p.seqMajor != 0) {
        uint h = row % p.H;
        i = (row / p.H) % p.S;
        uint b = row / (p.H * p.S);
        kb = (ulong(b) * p.Sk * p.H + h) * D;
        ks = ulong(p.H) * D;
    } else {
        uint bh = row / p.S;
        i = row % p.S;
        kb = ulong(bh) * p.Sk * D;
        ks = D;
    }
    ulong qo = ulong(row) * D; // q and out share the layout
    for (uint d = lid; d < D; d += AT) { qs[d] = ldx(q, qo + d, c); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint jMax = p.causal != 0 ? min(p.prior + i + 1, p.Sk) : p.Sk;

    float acc[MAXD / AT];
    for (uint t = 0; t < MAXD / AT; t++) { acc[t] = 0.0f; }
    float m = NEG;
    float l = 0.0f;

    for (uint j0 = 0; j0 < jMax; j0 += AT) {
        uint j = j0 + lid;
        float s = NEG;
        if (j < jMax) {
            ulong kr = kb + ulong(j) * ks;
            float dot = 0.0f;
            for (uint d = 0; d < D; d++) { dot += qs[d] * ldx(k, kr + d, c); }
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
        uint a = 0;
        for (uint d = lid; d < D; d += AT) {
            float x = acc[a] * corr;
            for (uint t = 0; t < nt; t++) { x += sc[t] * ldx(v, kb + ulong(j0 + t) * ks + d, c); }
            acc[a] = x;
            a++;
        }
        m = mNew;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = l > 0.0f ? 1.0f / l : 0.0f;
    uint a = 0;
    for (uint d = lid; d < D; d += AT) {
        stx(out, qo + d, acc[a] * inv, p.oc);
        a++;
    }
}

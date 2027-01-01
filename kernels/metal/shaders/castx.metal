// The casts cast.metal and fp8.metal leave out, and FP8 activation
// quantisation. Dtype codes as f16util.metal (0 f32, 1 bf16, 2 f16) plus
// 3 for F8E4M3. Library castx is common.metal + f16util.metal + this file.

// v as F8E4M3, nearest even, saturating to +-448 (NaN: 0x7f), bit for bit
// dtype.F8FromF32.
inline uchar f32_to_f8(float v) {
    if (isnan(v)) { return uchar(0x7fu); }
    uint u = as_type<uint>(v);
    uint sign = (u >> 24) & 0x80u;
    float a = fabs(v);
    if (a >= 448.0f) { return uchar(sign | 0x7eu); }
    if (a < 0.015625f) { return uchar(sign | uint(rint(a * 512.0f))); } // m * 2^-9, m <= 8
    uint b = as_type<uint>(a);
    return uchar(sign | ((((b + 0x7ffffu + ((b >> 20) & 1u)) >> 20) - 960u) & 0xffu));
}

struct CastXParams {
    uint n;
    uint ci; // input code
    uint co; // output code
    uint pad0;
};

// One thread per element: out = in converted (through f32, exact for the
// inputs) and rounded once.
kernel void cast_x(device const uchar* in [[buffer(0)]],
                   device uchar* out [[buffer(1)]],
                   constant CastXParams& p [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    float v = p.ci == 3u ? f8_to_f32(in[i]) : ldx(in, i, p.ci);
    if (p.co == 3u) {
        out[i] = f32_to_f8(v);
        return;
    }
    stx(out, i, v, p.co);
}

// quant_act_f8, as the CPU's quantActF8CPU: scale = max|x| / 448 (1 when
// all are 0), codes = e4m3(x / scale) saturating at 448. Three dispatches:
// qa_amax (partial maxima, one per threadgroup), qa_scale (one
// threadgroup: the scale), qa_codes (one thread per value).
struct QuantActParams {
    uint n;
    uint c;        // x's dtype code
    uint parts;    // qa_amax threadgroups
    float mul;     // 1/448 in f32
};

kernel void qa_amax(device const uchar* x [[buffer(0)]],
                    device float* part [[buffer(1)]],
                    constant QuantActParams& p [[buffer(2)]],
                    uint g [[threadgroup_position_in_grid]],
                    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    float m = 0.0f;
    for (ulong i = ulong(g) * WG + tid; i < p.n; i += ulong(p.parts) * WG) {
        m = max(m, fabs(ldx(x, i, p.c)));
    }
    m = tg_max(sh, tid, m);
    if (tid == 0) { part[g] = m; }
}

kernel void qa_scale(device const float* part [[buffer(0)]],
                     device float* scale [[buffer(1)]],
                     constant QuantActParams& p [[buffer(2)]],
                     uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[WG];
    float m = 0.0f;
    for (uint i = tid; i < p.parts; i += WG) { m = max(m, part[i]); }
    m = tg_max(sh, tid, m);
    if (tid == 0) { scale[0] = m > 0.0f ? m * p.mul : 1.0f; }
}

kernel void qa_codes(device const uchar* x [[buffer(0)]],
                     device const float* scale [[buffer(1)]],
                     device uchar* out [[buffer(2)]],
                     constant QuantActParams& p [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    float inv = 1.0f / scale[0];
    float v = ldx(x, i, p.c) * inv;
    uint sign = (as_type<uint>(v) >> 24) & 0x80u;
    float a = fabs(v);
    uint code;
    if (a < 0.015625f) {
        code = uint(rint(a * 512.0f));
    } else {
        uint b = as_type<uint>(isnan(a) ? a : min(a, 448.0f));
        code = (((b + 0x7ffffu + ((b >> 20) & 1u)) >> 20) - 960u) & 0xffu;
    }
    out[i] = uchar(code | sign);
}

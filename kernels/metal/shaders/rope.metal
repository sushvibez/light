// Rotary position embedding on contiguous f32 (..., seq, headDim): one
// thread per (row, i < headDim/2), row = flattened (..., seq) index.
// theta = pos[row % seq] · invFreq[i] (invFreq from the host, in f64 like
// the CPU kernel). mode 0 rotate-half pairs (i, i + half), mode 1
// interleaved (2i, 2i + 1). Positions are I64: the low words are read.
// (Ported from rope.wgsl.)

struct RopeParams {
    uint hd;
    uint seq;
    uint rows;
    uint mode;
};

kernel void rope(device const float* x [[buffer(0)]],
                 device const int* pos [[buffer(1)]],
                 device const float* invf [[buffer(2)]],
                 device float* out [[buffer(3)]],
                 constant RopeParams& p [[buffer(4)]],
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
    float x0 = x[a];
    float x1 = x[b];
    out[a] = x0 * c - x1 * s;
    out[b] = x0 * s + x1 * c;
}

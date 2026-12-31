// f32 <-> bf16 / f16 casts, one thread per element (16-bit values are
// addressed directly; Metal has byte-addressable stores).
// mode 0 f32 -> bf16, 1 bf16 -> f32, 2 f32 -> f16, 3 f16 -> f32.
// (Rounding as cast16.wgsl: nearest even, bit for bit dtype's Go code.)

struct CastParams {
    uint mode;
    uint n;
    uint pad0;
    uint pad1;
};

kernel void cast_narrow(device const float* in [[buffer(0)]],
                        device ushort* out [[buffer(1)]],
                        constant CastParams& p [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    out[i] = p.mode == 0 ? f32_to_bf16(in[i]) : f32_to_f16(in[i]);
}

kernel void cast_widen(device const ushort* in [[buffer(0)]],
                       device float* out [[buffer(1)]],
                       constant CastParams& p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    out[i] = p.mode == 1 ? bf16_to_f32(in[i]) : f16_to_f32(in[i]);
}

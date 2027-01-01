// Helpers of the 16-bit and FP8 libraries (shaders.go's libDeps puts this
// file after common.metal). Dtype codes, as dcode in half.go: 0 f32,
// 1 bf16, 2 f16. Every kernel that uses them computes in f32 and rounds
// once on store, as the CPU's 16-bit kernels do.

inline float ld16(ushort v, uint c) { return c == 2u ? f16_to_f32(v) : bf16_to_f32(v); }

inline ushort st16(float f, uint c) { return c == 2u ? f32_to_f16(f) : f32_to_bf16(f); }

// Element i of a buffer of dtype code c, widened to f32.
inline float ldx(device const uchar* p, ulong i, uint c) {
    if (c == 0u) { return ((device const float*)p)[i]; }
    return ld16(((device const ushort*)p)[i], c);
}

// Store v as element i of a buffer of dtype code c.
inline void stx(device uchar* p, ulong i, float v, uint c) {
    if (c == 0u) {
        ((device float*)p)[i] = v;
        return;
    }
    ((device ushort*)p)[i] = st16(v, c);
}

// v rounded to the precision of code c (f32: unchanged).
inline float round_to(float v, uint c) { return c == 0u ? v : ld16(st16(v, c), c); }

// F8E4M3 (bias 7, no infinities, 0x7f / 0xff NaN) to f32, exactly
// (as fp8_block_dequant.wgsl and dtype.Float8.ToF32).
inline float f8_to_f32(uint c) {
    uint sign = (c & 0x80u) << 24;
    uint e = (c >> 3) & 0xfu;
    uint m = c & 7u;
    if (e == 0u) { return as_type<float>(sign | as_type<uint>(float(m) * 0.001953125f)); }
    if (e == 15u && m == 7u) { return as_type<float>(sign | 0x7fc00000u); }
    return as_type<float>(sign | ((e + 120u) << 23) | (m << 20));
}

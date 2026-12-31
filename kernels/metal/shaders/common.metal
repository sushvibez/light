// Prepended to every Light Metal library (kernels/metal/shaders.go): the
// standard library and helpers shared by several kernels. Compiled at run
// time with fast math off, so exp / log / division are IEEE-accurate.
#include <metal_stdlib>
using namespace metal;

// Threads per threadgroup of the 1-D and row kernels.
#define WG 256u

// Tree-sum of one value per thread over a WG-thread threadgroup; every
// thread gets the total. sh must hold WG floats.
inline float tg_sum(threadgroup float* sh, uint tid, float v) {
    sh[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = WG / 2; s > 0; s >>= 1) {
        if (tid < s) { sh[tid] += sh[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Tree-max, as tg_sum.
inline float tg_max(threadgroup float* sh, uint tid, float v) {
    sh[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = WG / 2; s > 0; s >>= 1) {
        if (tid < s) { sh[tid] = max(sh[tid], sh[tid + s]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// bf16 / f16 bits <-> f32. Narrowing rounds to nearest even, bit for bit
// dtype's Go conversions (NaN stays a quiet NaN); widening is exact.
inline float bf16_to_f32(ushort h) { return as_type<float>(uint(h) << 16); }

inline ushort f32_to_bf16(float f) {
    uint x = as_type<uint>(f);
    if ((x & 0x7fffffffu) > 0x7f800000u) { return ushort((x >> 16) | 0x40u); }
    uint lsb = (x >> 16) & 1u;
    return ushort((x + 0x7fffu + lsb) >> 16);
}

inline float f16_to_f32(ushort h) { return float(as_type<half>(h)); }

inline ushort f32_to_f16(float f) {
    uint x = as_type<uint>(f);
    uint sign = (x >> 16) & 0x8000u;
    uint e = (x >> 23) & 0xffu;
    uint m = x & 0x7fffffu;
    if (e == 0xffu) {
        if (m == 0u) { return ushort(sign | 0x7c00u); }
        return ushort(sign | 0x7c00u | (m >> 13) | 0x200u);
    }
    if (e < 103u) { return ushort(sign); }
    if (e > 142u) { return ushort(sign | 0x7c00u); }
    if (e < 113u) {
        uint mm = m | 0x800000u;
        uint shift = 126u - e;
        uint h = mm >> shift;
        uint rem = mm & ((1u << shift) - 1u);
        uint half_ = 1u << (shift - 1u);
        if (rem > half_ || (rem == half_ && (h & 1u) == 1u)) { h += 1u; }
        return ushort(sign | h);
    }
    uint v = ((e - 112u) << 10) | (m >> 13);
    uint rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (v & 1u) == 1u)) { v += 1u; }
    return ushort(sign | v);
}

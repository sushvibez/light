// gather, scatter, scatter_add and index_add along one axis of contiguous
// tensors viewed as (outer, axis, inner), with I64 indices. gather and
// scatter move raw elements of 2, 4 or 8 bytes (every dtype of that
// width); the adds are f32, i32 (wrapping, as Go) or 16-bit (code c,
// f16util.metal: each update added in f32 and rounded once, as the CPU's
// scatterAddHalfKernel). An index outside the axis gathers 0 or skips its
// write (as CUDA; the CPU reports an error). Library index is
// common.metal + f16util.metal + this file.
//
// The scatter kernels run one thread per (outer, inner) column, walking
// the source axis in order: no two threads touch the same output element,
// duplicate indices resolve as on the CPU (the last write wins, the sums
// run in the CPU's order), and the results match it bit for bit.

struct IndexParams {
    uint n;       // gather: output elements; scatter: outer · inner
    uint outAxis; // the output's length along the axis
    uint srcAxis; // the source's length along the axis
    uint inner;
    uint oneD;    // index_add: one index per source slice
    uint c;       // 16-bit adds: dtype code
    uint pad0;
    uint pad1;
};

// out[o, j, i] = src[o, idx[o, j, i], i].
template <typename T>
inline void gather_impl(device const T* src, device const long* idx, device T* out,
                        constant IndexParams& p, uint t) {
    if (t >= p.n) { return; }
    uint in = t % p.inner;
    uint o = t / p.inner / p.outAxis;
    long r = idx[t];
    out[t] = (r >= 0 && r < long(p.srcAxis)) ? src[(ulong(o) * p.srcAxis + ulong(r)) * p.inner + in] : T(0);
}

// The output element source element si of column t lands on, or -1.
inline long scatter_dst(device const long* idx, constant IndexParams& p, uint o, uint in, uint j, ulong si) {
    long r = p.oneD != 0 ? idx[j] : idx[si];
    if (r < 0 || r >= long(p.outAxis)) { return -1; }
    return long((ulong(o) * p.outAxis + ulong(r)) * p.inner + in);
}

// out[o, idx[o, j, i], i] = src[o, j, i], j in order.
template <typename T>
inline void scatter_impl(device const T* src, device const long* idx, device T* out,
                         constant IndexParams& p, uint t) {
    if (t >= p.n) { return; }
    uint in = t % p.inner;
    uint o = t / p.inner;
    for (uint j = 0; j < p.srcAxis; j++) {
        ulong si = (ulong(o) * p.srcAxis + j) * p.inner + in;
        long oi = scatter_dst(idx, p, o, in, j, si);
        if (oi >= 0) { out[oi] = src[si]; }
    }
}

#define GATHER_KERNELS(SUF, T)                                                             \
kernel void gather_##SUF(device const T* src [[buffer(0)]],                                \
                         device const long* idx [[buffer(1)]],                             \
                         device T* out [[buffer(2)]],                                      \
                         constant IndexParams& p [[buffer(3)]],                            \
                         uint t [[thread_position_in_grid]]) { gather_impl(src, idx, out, p, t); } \
kernel void scatter_##SUF(device const T* src [[buffer(0)]],                               \
                          device const long* idx [[buffer(1)]],                            \
                          device T* out [[buffer(2)]],                                     \
                          constant IndexParams& p [[buffer(3)]],                           \
                          uint t [[thread_position_in_grid]]) { scatter_impl(src, idx, out, p, t); }

GATHER_KERNELS(u16, ushort)
GATHER_KERNELS(u32, uint)
GATHER_KERNELS(u64, ulong)

// out[o, idx, i] += src[o, j, i] (scatter_add: idx[o, j, i]; index_add:
// idx[j]), f32.
kernel void scatter_add_f32(device const float* src [[buffer(0)]],
                            device const long* idx [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant IndexParams& p [[buffer(3)]],
                            uint t [[thread_position_in_grid]]) {
    if (t >= p.n) { return; }
    uint in = t % p.inner;
    uint o = t / p.inner;
    for (uint j = 0; j < p.srcAxis; j++) {
        ulong si = (ulong(o) * p.srcAxis + j) * p.inner + in;
        long oi = scatter_dst(idx, p, o, in, j, si);
        if (oi >= 0) { out[oi] = out[oi] + src[si]; }
    }
}

// i32, added as uint: two's-complement wraparound, as Go's int32.
kernel void scatter_add_i32(device const uint* src [[buffer(0)]],
                            device const long* idx [[buffer(1)]],
                            device uint* out [[buffer(2)]],
                            constant IndexParams& p [[buffer(3)]],
                            uint t [[thread_position_in_grid]]) {
    if (t >= p.n) { return; }
    uint in = t % p.inner;
    uint o = t / p.inner;
    for (uint j = 0; j < p.srcAxis; j++) {
        ulong si = (ulong(o) * p.srcAxis + j) * p.inner + in;
        long oi = scatter_dst(idx, p, o, in, j, si);
        if (oi >= 0) { out[oi] = out[oi] + src[si]; }
    }
}

// BF16 / F16 (code c): each update in f32, rounded once.
kernel void scatter_add_h(device const ushort* src [[buffer(0)]],
                          device const long* idx [[buffer(1)]],
                          device ushort* out [[buffer(2)]],
                          constant IndexParams& p [[buffer(3)]],
                          uint t [[thread_position_in_grid]]) {
    if (t >= p.n) { return; }
    uint c = p.c;
    uint in = t % p.inner;
    uint o = t / p.inner;
    for (uint j = 0; j < p.srcAxis; j++) {
        ulong si = (ulong(o) * p.srcAxis + j) * p.inner + in;
        long oi = scatter_dst(idx, p, o, in, j, si);
        if (oi >= 0) { out[oi] = st16(ld16(out[oi], c) + ld16(src[si], c), c); }
    }
}

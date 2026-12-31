// Layout and selection kernels on raw elements (1, 2, 4 or 8 bytes:
// uchar / ushort / uint / ulong), so one kernel serves every dtype of
// that width: index_select (embedding rows), concat slabs, zero pad along
// one axis, nearest upsampling, where; and the comparisons with a U8 (0/1)
// output. Ported from the WGSL set (indexselect.wgsl, pad.wgsl,
// upsample_nearest.wgsl, where.wgsl, compare.wgsl), which packs bytes into
// words; MSL addresses them directly. One thread per output element.

// index_select along axis 0: out[r, c] = src[idx[r], c] over rows of
// rowLen units; an index outside [0, rows) gives a zero row (as CUDA; the
// CPU reports an error).
struct GatherParams {
    uint n;      // output units
    uint rowLen; // units per row
    uint rows;   // src rows
    uint idx64;  // 1: I64 indices, 0: I32
};

template <typename T>
inline void index_select_impl(device const T* src, device const uchar* idx, device T* out,
                              constant GatherParams& p, uint i) {
    if (i >= p.n) { return; }
    uint row = i / p.rowLen;
    uint c = i % p.rowLen;
    long r = p.idx64 != 0 ? reinterpret_cast<device const long*>(idx)[row]
                          : long(reinterpret_cast<device const int*>(idx)[row]);
    out[i] = (r >= 0 && r < long(p.rows)) ? src[ulong(r) * p.rowLen + c] : T(0);
}

// One concat input: its (outer, srcRow) slab lands at column dstOff of the
// (outer, dstRow) output.
struct SlabParams {
    uint n;      // input units
    uint srcRow;
    uint dstRow;
    uint dstOff;
};

template <typename T>
inline void slab_impl(device const T* src, device T* out, constant SlabParams& p, uint i) {
    if (i >= p.n) { return; }
    out[ulong(i / p.srcRow) * p.dstRow + p.dstOff + i % p.srcRow] = src[i];
}

// Zero padding of axis len inLen to outLen (left zeros first) in a tensor
// viewed as (outer, len, inner).
struct PadParams {
    uint n;
    uint outLen;
    uint inner;
    uint left;
    uint inLen;
    uint pad0;
    uint pad1;
    uint pad2;
};

template <typename T>
inline void pad_impl(device const T* src, device T* out, constant PadParams& p, uint i) {
    if (i >= p.n) { return; }
    uint in = i % p.inner;
    uint t = (i / p.inner) % p.outLen;
    uint o = i / (p.inner * p.outLen);
    if (t < p.left || t >= p.left + p.inLen) {
        out[i] = T(0);
        return;
    }
    out[i] = src[(ulong(o) * p.inLen + (t - p.left)) * p.inner + in];
}

// Nearest upsampling of (N, C, H, W) by integer factors (sh, sw).
struct UpParams {
    uint n;
    uint OH;
    uint OW;
    uint H;
    uint W;
    uint sh;
    uint sw;
    uint pad0;
};

template <typename T>
inline void upsample_impl(device const T* src, device T* out, constant UpParams& p, uint i) {
    if (i >= p.n) { return; }
    uint plane = p.OH * p.OW;
    uint nc = i / plane;
    uint rem = i % plane;
    uint oy = rem / p.OW;
    uint ox = rem % p.OW;
    out[i] = src[ulong(nc) * p.H * p.W + (oy / p.sh) * p.W + ox / p.sw];
}

// where: out = cond != 0 ? a : b, all three broadcast to the output.
// shp: dims[rank], cStrides[rank], aStrides[rank], bStrides[rank].
struct WhereParams {
    uint n;
    uint rank;
    uint pad0;
    uint pad1;
};

template <typename T>
inline void where_impl(device const uchar* c, device const T* a, device const T* b, device T* out,
                       constant int* shp, constant WhereParams& p, uint i) {
    if (i >= p.n) { return; }
    uint rank = p.rank;
    uint rem = i;
    long co = 0;
    long ao = 0;
    long bo = 0;
    for (uint k = 0; k < rank; k++) {
        uint ax = rank - 1 - k;
        uint d = uint(shp[ax]);
        long x = long(rem % d);
        rem /= d;
        co += x * shp[rank + ax];
        ao += x * shp[2 * rank + ax];
        bo += x * shp[3 * rank + ax];
    }
    out[i] = c[co] != 0 ? a[ao] : b[bo];
}

#define LAYOUT_KERNELS(SUF, T) \
kernel void index_select_##SUF(device const T* src [[buffer(0)]], device const uchar* idx [[buffer(1)]], \
                               device T* out [[buffer(2)]], constant GatherParams& p [[buffer(3)]], \
                               uint i [[thread_position_in_grid]]) { index_select_impl<T>(src, idx, out, p, i); } \
kernel void slab_##SUF(device const T* src [[buffer(0)]], device T* out [[buffer(1)]], \
                       constant SlabParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) { slab_impl<T>(src, out, p, i); } \
kernel void pad_##SUF(device const T* src [[buffer(0)]], device T* out [[buffer(1)]], \
                      constant PadParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) { pad_impl<T>(src, out, p, i); } \
kernel void upsample_nearest_##SUF(device const T* src [[buffer(0)]], device T* out [[buffer(1)]], \
                                   constant UpParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) { upsample_impl<T>(src, out, p, i); } \
kernel void where_##SUF(device const uchar* c [[buffer(0)]], device const T* a [[buffer(1)]], device const T* b [[buffer(2)]], \
                        device T* out [[buffer(3)]], constant int* shp [[buffer(4)]], constant WhereParams& p [[buffer(5)]], \
                        uint i [[thread_position_in_grid]]) { where_impl<T>(c, a, b, out, shp, p, i); }

LAYOUT_KERNELS(u8, uchar)
LAYOUT_KERNELS(u16, ushort)
LAYOUT_KERNELS(u32, uint)
LAYOUT_KERNELS(u64, ulong)

// Comparisons (U8 0/1 output, broadcast): op 0 lt 1 le 2 gt 3 ge 4 eq 5 ne,
// 6 logical_and 7 logical_or 8 logical_not (a only; the launcher binds a
// twice). NaN compares false except for ne, as on the CPU.
// shp: dims[rank], aStrides[rank], bStrides[rank].
struct CmpParams {
    uint op;
    uint n;
    uint rank;
    uint pad0;
};

template <typename T>
inline uchar cmp_apply(uint op, T x, T y) {
    switch (op) {
        case 0: return x < y ? 1 : 0;
        case 1: return x <= y ? 1 : 0;
        case 2: return x > y ? 1 : 0;
        case 3: return x >= y ? 1 : 0;
        case 4: return x == y ? 1 : 0;
        case 5: return x != y ? 1 : 0;
        case 6: return (x != T(0) && y != T(0)) ? 1 : 0;
        case 7: return (x != T(0) || y != T(0)) ? 1 : 0;
        case 8: return x == T(0) ? 1 : 0;
        default: return 0;
    }
}

template <typename T>
inline void cmp_impl(device const T* a, device const T* b, device uchar* out,
                     constant int* shp, constant CmpParams& p, uint i) {
    if (i >= p.n) { return; }
    uint rank = p.rank;
    uint rem = i;
    long ao = 0;
    long bo = 0;
    for (uint k = 0; k < rank; k++) {
        uint ax = rank - 1 - k;
        uint d = uint(shp[ax]);
        long x = long(rem % d);
        rem /= d;
        ao += x * shp[rank + ax];
        bo += x * shp[2 * rank + ax];
    }
    out[i] = cmp_apply<T>(p.op, a[ao], b[bo]);
}

#define CMP_KERNEL(SUF, T) \
kernel void cmp_##SUF(device const T* a [[buffer(0)]], device const T* b [[buffer(1)]], device uchar* out [[buffer(2)]], \
                      constant int* shp [[buffer(3)]], constant CmpParams& p [[buffer(4)]], \
                      uint i [[thread_position_in_grid]]) { cmp_impl<T>(a, b, out, shp, p, i); }

CMP_KERNEL(f32, float)
CMP_KERNEL(f16, half)
CMP_KERNEL(i32, int)
CMP_KERNEL(i64, long)
CMP_KERNEL(u8, uchar)

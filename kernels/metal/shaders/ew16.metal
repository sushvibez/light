// BF16 / F16 elementwise kernels: elementwise.metal's binop / unop on
// values widened to f32, each result rounded once to the tensor's dtype
// (the CPU's binaryBF16Op / unaryHalfOp contract). Library ew16 is
// common.metal + elementwise.metal + f16util.metal + this file.

struct Ew16Params {
    uint op;
    uint n;
    float p0;
    float p1;
    uint dt; // 1 bf16, 2 f16
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void binary16(device const ushort* a [[buffer(0)]],
                     device const ushort* b [[buffer(1)]],
                     device ushort* out [[buffer(2)]],
                     constant Ew16Params& p [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    out[i] = st16(binop(p.op, ld16(a[i], p.dt), ld16(b[i], p.dt)), p.dt);
}

// Broadcast / strided form: shp = dims[rank], aStrides[rank],
// bStrides[rank] in elements (broadcast axes carry stride 0).
struct Strided16Params {
    uint op;
    uint n;
    uint rank;
    uint dt;
};

kernel void binary16_strided(device const ushort* a [[buffer(0)]],
                             device const ushort* b [[buffer(1)]],
                             device ushort* out [[buffer(2)]],
                             constant int* shp [[buffer(3)]],
                             constant Strided16Params& p [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    uint rank = p.rank;
    uint rem = i;
    int ao = 0;
    int bo = 0;
    for (uint k = 0; k < rank; k++) {
        uint ax = rank - 1 - k;
        uint d = uint(shp[ax]);
        int c = int(rem % d);
        rem /= d;
        ao += c * shp[rank + ax];
        bo += c * shp[2 * rank + ax];
    }
    out[i] = st16(binop(p.op, ld16(a[ao], p.dt), ld16(b[bo], p.dt)), p.dt);
}

kernel void unary16(device const ushort* a [[buffer(0)]],
                    device ushort* out [[buffer(1)]],
                    constant Ew16Params& p [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    out[i] = st16(unop(p.op, ld16(a[i], p.dt), p.p0, p.p1), p.dt);
}

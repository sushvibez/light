// Matmuls over F32 / BF16 / F16 operands in any combination (BF16 / F16
// matmul and matmul_batched, matmul_mixed): matmul.metal's tile and decode
// GEMV with each operand read through its dtype code (f16util.metal),
// products and accumulation in f32 and one rounding of the result to the
// output's dtype, the CPU's matmulBF16Kernel / matmulMixedKernel contract.
// ra (non-zero for an F32 A times a 16-bit B, matmul_mixed) rounds each A
// value to B's precision first, as the CPU reference does. Library mmx is
// common.metal + f16util.metal + this file.

#define TILE 16u
#define TS 17u
#define MAXM 8u

struct MMXParams {
    uint M;
    uint N;
    uint K;
    uint transB; // B is the row-major (N, K) block read transposed
    uint ca;     // dtype codes of A, B, C
    uint cb;
    uint cc;
    uint ra;     // A's rounding code (0: none)
};

// C[z] = A[z] · B[z] for batch z = grid z (0 for a plain matmul); one
// TILE x TILE output tile per threadgroup, as mm_tile in matmul.metal.
kernel void mmx(device const uchar* A [[buffer(0)]],
                device const uchar* B [[buffer(1)]],
                device uchar* C [[buffer(2)]],
                constant MMXParams& p [[buffer(3)]],
                uint3 g [[threadgroup_position_in_grid]],
                uint3 l [[thread_position_in_threadgroup]]) {
    threadgroup float ta[TILE * TS];
    threadgroup float tb[TILE * TS];
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    ulong z = g.z;
    ulong aBase = z * ulong(M) * K;
    ulong bBase = z * ulong(K) * N;
    ulong cBase = z * ulong(M) * N;
    uint lx = l.x;
    uint ly = l.y;
    uint row = g.y * TILE + ly;
    uint col = g.x * TILE + lx;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += TILE) {
        ta[ly * TS + lx] = (row < M && k0 + lx < K) ? round_to(ldx(A, aBase + ulong(row) * K + k0 + lx, p.ca), p.ra) : 0.0f;
        if (p.transB == 0) {
            tb[ly * TS + lx] = (k0 + ly < K && col < N) ? ldx(B, bBase + ulong(k0 + ly) * N + col, p.cb) : 0.0f;
        } else {
            uint n2 = g.x * TILE + ly;
            tb[lx * TS + ly] = (n2 < N && k0 + lx < K) ? ldx(B, bBase + ulong(n2) * K + k0 + lx, p.cb) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k++) { acc += ta[ly * TS + k] * tb[k * TS + lx]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) { stx(C, cBase + ulong(row) * N + col, acc, p.cc); }
}

// Decode GEMV for M <= MAXM and a transposed B (the (N, K) weight): one
// threadgroup per output column n, WG threads striding k, then a tree
// reduction per row (gemv_impl in matmul.metal).
kernel void gemvx(device const uchar* A [[buffer(0)]],
                  device const uchar* B [[buffer(1)]],
                  device uchar* C [[buffer(2)]],
                  constant MMXParams& p [[buffer(3)]],
                  uint n [[threadgroup_position_in_grid]],
                  uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[MAXM * WG];
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    if (n >= N) { return; }
    float acc[MAXM];
    for (uint m = 0; m < MAXM; m++) { acc[m] = 0.0f; }
    ulong wr = ulong(n) * K;
    for (uint k = tid; k < K; k += WG) {
        float wv = ldx(B, wr + k, p.cb);
        for (uint m = 0; m < M; m++) { acc[m] += round_to(ldx(A, ulong(m) * K + k, p.ca), p.ra) * wv; }
    }
    for (uint m = 0; m < M; m++) { sh[m * WG + tid] = acc[m]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = WG / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (uint m = 0; m < M; m++) { sh[m * WG + tid] += sh[m * WG + tid + s]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < M) { stx(C, ulong(tid) * N + n, sh[tid * WG], p.cc); }
}

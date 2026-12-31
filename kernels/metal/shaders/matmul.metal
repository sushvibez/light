// F32 matmuls: tiled C[M, N] = A[M, K] · B with B row-major [K, N] or the
// row-major [N, K] weight read transposed (nn.Linear's W^T view), the
// batched form, a decode GEMV for M <= 8, and the same tile / GEMV over a
// 16-bit (bf16 / f16) weight widened to f32 on load (matmul_w16).
// (Designs from matmul.wgsl, batchedmatmul.wgsl, gemv.wgsl, matmul16.wgsl.)

#define TILE 16u
#define TS 17u // padded tile row: no bank conflicts on the column reads
#define MAXM 8u

struct MMParams {
    uint M;
    uint N;
    uint K;
    uint flag; // f32: transB; 16-bit: 0 bf16, 1 f16
};

inline float widen(float v, uint mode) { return v; }
inline float widen(ushort v, uint mode) { return mode == 1 ? f16_to_f32(v) : bf16_to_f32(v); }

// One TILE x TILE output tile per threadgroup; thread (lx, ly) owns
// C[row = gy·TILE + ly, col = gx·TILE + lx]. ta[ly][k] = A[row, k0 + k],
// tb[k][lx] = B[k0 + k, col]. Loads are coalesced along lx in both layouts.
template <typename T>
inline void mm_tile(device const float* A, device const T* B, device float* C,
                    uint M, uint N, uint K, bool transB, uint mode,
                    uint gx, uint gy, uint lx, uint ly,
                    threadgroup float* ta, threadgroup float* tb) {
    uint row = gy * TILE + ly;
    uint col = gx * TILE + lx;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += TILE) {
        ta[ly * TS + lx] = (row < M && k0 + lx < K) ? A[row * K + k0 + lx] : 0.0f;
        if (!transB) {
            tb[ly * TS + lx] = (k0 + ly < K && col < N) ? widen(B[(k0 + ly) * N + col], mode) : 0.0f;
        } else {
            uint n2 = gx * TILE + ly;
            tb[lx * TS + ly] = (n2 < N && k0 + lx < K) ? widen(B[n2 * K + k0 + lx], mode) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k++) { acc += ta[ly * TS + k] * tb[k * TS + lx]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) { C[row * N + col] = acc; }
}

kernel void matmul(device const float* a [[buffer(0)]],
                   device const float* b [[buffer(1)]],
                   device float* c [[buffer(2)]],
                   constant MMParams& p [[buffer(3)]],
                   uint3 g [[threadgroup_position_in_grid]],
                   uint3 l [[thread_position_in_threadgroup]]) {
    threadgroup float ta[TILE * TS];
    threadgroup float tb[TILE * TS];
    mm_tile<float>(a, b, c, p.M, p.N, p.K, p.flag == 1, 0, g.x, g.y, l.x, l.y, ta, tb);
}

// C[z] = A[z] · B[z]; A (batch, M, K), B (batch, K, N), grid z = batch.
kernel void matmul_batched(device const float* a [[buffer(0)]],
                           device const float* b [[buffer(1)]],
                           device float* c [[buffer(2)]],
                           constant MMParams& p [[buffer(3)]],
                           uint3 g [[threadgroup_position_in_grid]],
                           uint3 l [[thread_position_in_threadgroup]]) {
    threadgroup float ta[TILE * TS];
    threadgroup float tb[TILE * TS];
    ulong z = g.z;
    mm_tile<float>(a + z * p.M * p.K, b + z * p.K * p.N, c + z * p.M * p.N,
                   p.M, p.N, p.K, false, 0, g.x, g.y, l.x, l.y, ta, tb);
}

kernel void matmul_w16(device const float* a [[buffer(0)]],
                       device const ushort* w [[buffer(1)]],
                       device float* c [[buffer(2)]],
                       constant MMParams& p [[buffer(3)]],
                       uint3 g [[threadgroup_position_in_grid]],
                       uint3 l [[thread_position_in_threadgroup]]) {
    threadgroup float ta[TILE * TS];
    threadgroup float tb[TILE * TS];
    mm_tile<ushort>(a, w, c, p.M, p.N, p.K, true, p.flag, g.x, g.y, l.x, l.y, ta, tb);
}

// y[m, n] = sum_k x[m, k] · w[n, k] for M <= MAXM rows (decode): one
// threadgroup per output column n, WG threads stride k (adjacent threads
// read adjacent weights), then a tree reduction per row m.
template <typename T>
inline void gemv_impl(device const float* x, device const T* w, device float* y,
                      uint M, uint N, uint K, uint mode, uint n, uint tid,
                      threadgroup float* sh) {
    float acc[MAXM];
    for (uint m = 0; m < MAXM; m++) { acc[m] = 0.0f; }
    device const T* wr = w + ulong(n) * K;
    for (uint k = tid; k < K; k += WG) {
        float wv = widen(wr[k], mode);
        for (uint m = 0; m < M; m++) { acc[m] += x[m * K + k] * wv; }
    }
    for (uint m = 0; m < M; m++) { sh[m * WG + tid] = acc[m]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = WG / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (uint m = 0; m < M; m++) { sh[m * WG + tid] += sh[m * WG + tid + s]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < M) { y[tid * N + n] = sh[tid * WG]; }
}

kernel void gemv(device const float* x [[buffer(0)]],
                 device const float* w [[buffer(1)]],
                 device float* y [[buffer(2)]],
                 constant MMParams& p [[buffer(3)]],
                 uint n [[threadgroup_position_in_grid]],
                 uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[MAXM * WG];
    if (n >= p.N) { return; }
    gemv_impl<float>(x, w, y, p.M, p.N, p.K, 0, n, tid, sh);
}

kernel void gemv_w16(device const float* x [[buffer(0)]],
                     device const ushort* w [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     constant MMParams& p [[buffer(3)]],
                     uint n [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[MAXM * WG];
    if (n >= p.N) { return; }
    gemv_impl<ushort>(x, w, y, p.M, p.N, p.K, p.flag, n, tid, sh);
}

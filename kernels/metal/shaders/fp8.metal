// F8E4M3 kernels: the block-scaled dequantize (ops.DequantizeF8Block), the
// FP8-weight matmul / decode GEMV (ops.MatMulF8W: matmul_w8 and
// fp8_block_gemv), the GEMM of FP8 activations and weight (matmul_f8_act)
// and the F8E4M3 -> F32 / BF16 / F16 cast. A weight value
// is f8(code) · scale[n / bR, k / bC] formed in f32, exactly as the CPU's
// f8Row and fp8_block_dequant.wgsl form it. Library fp8 is common.metal +
// f16util.metal + this file; dtype codes as there.

#define TILE 16u
#define TS 17u
#define MAXM 8u

struct F8DqParams {
    uint n;  // R·C
    uint C;
    uint bR;
    uint bC;
    uint gc; // C / bC
    uint cc; // output dtype code
    uint pad0;
    uint pad1;
};

// out[r, c] = f8(w[r, c]) · s[r / bR, c / bC], one thread per element.
kernel void fp8_dequant(device const uchar* w [[buffer(0)]],
                        device const float* s [[buffer(1)]],
                        device uchar* out [[buffer(2)]],
                        constant F8DqParams& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    uint r = i / p.C;
    uint c = i % p.C;
    float v = f8_to_f32(uint(w[i])) * s[(r / p.bR) * p.gc + c / p.bC];
    stx(out, i, v, p.cc);
}

struct MM8Params {
    uint M;
    uint N;
    uint K;
    uint bR;
    uint bC;
    uint gk; // K / bC
    uint ca; // x's dtype code
    uint cc; // out's dtype code
};

inline float w8(device const uchar* w, device const float* s, uint n, uint k, uint K, uint bR, uint bC, uint gk) {
    return f8_to_f32(uint(w[ulong(n) * K + k])) * s[(n / bR) * gk + k / bC];
}

// y = x · Wᵀ, x (M, K), W (N, K) codes + scale; tiled as mm_tile's
// transposed-B path in matmul.metal.
kernel void mm8(device const uchar* x [[buffer(0)]],
                device const uchar* w [[buffer(1)]],
                device const float* s [[buffer(2)]],
                device uchar* y [[buffer(3)]],
                constant MM8Params& p [[buffer(4)]],
                uint3 g [[threadgroup_position_in_grid]],
                uint3 l [[thread_position_in_threadgroup]]) {
    threadgroup float ta[TILE * TS];
    threadgroup float tb[TILE * TS];
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint lx = l.x;
    uint ly = l.y;
    uint row = g.y * TILE + ly;
    uint col = g.x * TILE + lx;
    uint n2 = g.x * TILE + ly;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += TILE) {
        ta[ly * TS + lx] = (row < M && k0 + lx < K) ? ldx(x, ulong(row) * K + k0 + lx, p.ca) : 0.0f;
        tb[lx * TS + ly] = (n2 < N && k0 + lx < K) ? w8(w, s, n2, k0 + lx, K, p.bR, p.bC, p.gk) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k++) { acc += ta[ly * TS + k] * tb[k * TS + lx]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) { stx(y, ulong(row) * N + col, acc, p.cc); }
}

// Decode (M <= MAXM): one threadgroup per output column n (gemv_impl).
kernel void gemv8(device const uchar* x [[buffer(0)]],
                  device const uchar* w [[buffer(1)]],
                  device const float* s [[buffer(2)]],
                  device uchar* y [[buffer(3)]],
                  constant MM8Params& p [[buffer(4)]],
                  uint n [[threadgroup_position_in_grid]],
                  uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[MAXM * WG];
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    if (n >= N) { return; }
    float acc[MAXM];
    for (uint m = 0; m < MAXM; m++) { acc[m] = 0.0f; }
    for (uint k = tid; k < K; k += WG) {
        float wv = w8(w, s, n, k, K, p.bR, p.bC, p.gk);
        for (uint m = 0; m < M; m++) { acc[m] += ldx(x, ulong(m) * K + k, p.ca) * wv; }
    }
    for (uint m = 0; m < M; m++) { sh[m * WG + tid] = acc[m]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = WG / 2; st > 0; st >>= 1) {
        if (tid < st) {
            for (uint m = 0; m < M; m++) { sh[m * WG + tid] += sh[m * WG + tid + st]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < M) { stx(y, ulong(tid) * N + n, sh[tid * WG], p.cc); }
}

struct MM8AParams {
    uint M;
    uint N;
    uint K;
    float ws; // the weight's scale
};

// matmul_f8_act (ops.QuantAct.MatMulF8Into), as the CPU's matmulF8ActCPU:
// y (M, N) f32 = (xs[0] · ws) · f8(x) (M, K) @ f8(w) (N, K)ᵀ, both operands
// E4M3 codes widened exactly to f32 and summed in f32 (Apple GPUs have no
// FP8 units). Tiled as mm8.
kernel void mm8a(device const uchar* x [[buffer(0)]],
                 device const float* xs [[buffer(1)]],
                 device const uchar* w [[buffer(2)]],
                 device float* y [[buffer(3)]],
                 constant MM8AParams& p [[buffer(4)]],
                 uint3 g [[threadgroup_position_in_grid]],
                 uint3 l [[thread_position_in_threadgroup]]) {
    threadgroup float ta[TILE * TS];
    threadgroup float tb[TILE * TS];
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint lx = l.x;
    uint ly = l.y;
    uint row = g.y * TILE + ly;
    uint col = g.x * TILE + lx;
    uint n2 = g.x * TILE + ly;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += TILE) {
        ta[ly * TS + lx] = (row < M && k0 + lx < K) ? f8_to_f32(uint(x[ulong(row) * K + k0 + lx])) : 0.0f;
        tb[lx * TS + ly] = (n2 < N && k0 + lx < K) ? f8_to_f32(uint(w[ulong(n2) * K + k0 + lx])) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k++) { acc += ta[ly * TS + k] * tb[k * TS + lx]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) { y[ulong(row) * N + col] = acc * (xs[0] * p.ws); }
}

struct CastF8Params {
    uint n;
    uint cc;
    uint pad0;
    uint pad1;
};

// F8E4M3 -> f32 / bf16 / f16 (exact: every E4M3 value fits all three).
kernel void cast_f8(device const uchar* in [[buffer(0)]],
                    device uchar* out [[buffer(1)]],
                    constant CastF8Params& p [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    stx(out, i, f8_to_f32(uint(in[i])), p.cc);
}

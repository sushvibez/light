// Grouped expert matmul (ops.MoEGemm), f32: for every sorted pair i with
// pair id p = pairs[i] and expert e = experts[i] (both I64, low word),
// out[p, n] = w(p) * input[row(p), :] . weights[e, n, :], one thread per
// (i, n); row(p) = p (one row per pair) or p / topk; w(p) = topkW[p] or 1.
// params: [pairs * N, N, K, sizeM], [topk, rowPerPair, useW, 0]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read>       weights: array<f32>;
@group(0) @binding(2) var<storage, read>       pairs: array<u32>;
@group(0) @binding(3) var<storage, read>       experts: array<u32>;
@group(0) @binding(4) var<storage, read>       topkW: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform>             params: array<vec4<u32>, 2>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x + gid.y * Y_STRIDE;
    if (t >= params[0].x) { return; }
    let N = params[0].y;
    let K = params[0].z;
    let sizeM = params[0].w;
    let i = t / N;
    let n = t % N;
    // A negative or out-of-range pair id (high word set, or >= sizeM) is skipped.
    if (pairs[2u * i + 1u] != 0u) { return; }
    let p = pairs[2u * i];
    if (p >= sizeM) { return; }
    let e = experts[2u * i];
    var r = p;
    if (params[1].y == 0u) { r = p / params[1].x; }
    let xb = r * K;
    let wb = (e * N + n) * K;
    var acc: f32 = 0.0;
    for (var k = 0u; k < K; k = k + 1u) {
        acc = acc + input[xb + k] * weights[wb + k];
    }
    if (params[1].z == 1u) { acc = acc * topkW[p]; }
    out[p * N + n] = acc;
}

// Grouped expert matmul with NVFP4 weights (ops.MoEGemmNVFP4), f32: for
// every sorted pair i with pair id p = pairs[i] and expert e = experts[i]
// (both I64, low word), out[p, n] = w(p) * global[e, n] *
// sum_b scale[e, n, b] * sum_j e2m1(code[e, n, 16b + j]) * x[row(p), 16b + j],
// one thread per (i, n). codes hold two E2M1 values a byte (the even column
// in the low nibble), scales one E4M3 byte per 16 values; both are read as
// u32 words. row(p) = p (one row per pair) or p / topk; w(p) = topkW[p] or 1.
// params: [pairs * N, N, K, sizeM], [topk, rowPerPair, useW, 0]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read>       codes: array<u32>;
@group(0) @binding(2) var<storage, read>       scales: array<u32>;
@group(0) @binding(3) var<storage, read>       gscale: array<f32>;
@group(0) @binding(4) var<storage, read>       pairs: array<u32>;
@group(0) @binding(5) var<storage, read>       experts: array<u32>;
@group(0) @binding(6) var<storage, read>       topkW: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform>             params: array<vec4<u32>, 2>;

const Y_STRIDE: u32 = 65535u * 256u;

fn e2m1(c: u32) -> f32 {
    var mags = array<f32, 8>(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0);
    let v = mags[c & 7u];
    return select(v, -v, (c & 8u) != 0u);
}

// An unsigned E4M3 scale (the sign bit is ignored).
fn ue4m3(c: u32) -> f32 {
    let e = (c >> 3u) & 0xfu;
    let m = c & 7u;
    if (e == 0u) { return f32(m) * 0.001953125; }
    return bitcast<f32>(((e + 120u) << 23u) | (m << 20u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x + gid.y * Y_STRIDE;
    if (t >= params[0].x) { return; }
    let N = params[0].y;
    let K = params[0].z;
    let sizeM = params[0].w;
    let i = t / N;
    let n = t % N;
    if (pairs[2u * i + 1u] != 0u) { return; }
    let p = pairs[2u * i];
    if (p >= sizeM) { return; }
    let e = experts[2u * i];
    var r = p;
    if (params[1].y == 0u) { r = p / params[1].x; }
    let xb = r * K;
    let row = e * N + n;
    let cw = row * (K / 8u);   // the row's first code word: K/2 bytes, a multiple of 8
    let sb = row * (K / 16u);  // the row's first scale byte
    var acc: f32 = 0.0;
    for (var b = 0u; b < K / 16u; b = b + 1u) {
        var part: f32 = 0.0;
        for (var w = 0u; w < 2u; w = w + 1u) {
            let word = codes[cw + 2u * b + w];
            for (var j = 0u; j < 4u; j = j + 1u) {
                let bt = (word >> (8u * j)) & 0xffu;
                let k = xb + 16u * b + 8u * w + 2u * j;
                part = part + e2m1(bt & 15u) * input[k] + e2m1(bt >> 4u) * input[k + 1u];
            }
        }
        let s = sb + b;
        acc = acc + part * ue4m3((scales[s >> 2u] >> (8u * (s & 3u))) & 0xffu);
    }
    acc = acc * gscale[row];
    if (params[1].z == 1u) { acc = acc * topkW[p]; }
    out[p * N + n] = acc;
}

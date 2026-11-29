// y[m, n] = sum_k x[m, k] * W[n, k] for M <= 8 rows of f32 x and an
// F8E4M3 weight W (N, K) stored one code per byte, four per u32 word
// (rows need not start on a word), W[n, k] = f8(code) * s[n / bR, k / bC]:
// decode-time nn.Linear with FP8 weights. One workgroup per output column;
// 64 threads stride over the row's codes.
// params[0]: [M, N, K, bR]; params[1]: [bC, K / bC, 0, 0]

@group(0) @binding(0) var<storage, read>       x: array<f32>;
@group(0) @binding(1) var<storage, read>       w: array<u32>;
@group(0) @binding(2) var<storage, read>       s: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform>             params: array<vec4<u32>, 2>;

const WG: u32 = 64u;
const MAXM: u32 = 8u;
var<workgroup> partial: array<f32, 512>; // WG x MAXM

// E4M3 (bias 7, no infinities, 0x7f / 0xff NaN) to f32, exactly.
fn f8(c: u32) -> f32 {
    let sign = (c & 0x80u) << 24u;
    let e = (c >> 3u) & 0xfu;
    let m = c & 7u;
    if (e == 0u) { return bitcast<f32>(sign | bitcast<u32>(f32(m) * 0.001953125)); }
    if (e == 15u && m == 7u) { return bitcast<f32>(sign | 0x7fc00000u); }
    return bitcast<f32>(sign | ((e + 120u) << 23u) | (m << 20u));
}

fn code(i: u32) -> u32 { return (w[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu; }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wid.x + wid.y * 65535u;
    let M = params[0].x;
    let N = params[0].y;
    let K = params[0].z;
    let bR = params[0].w;
    let bC = params[1].x;
    let gc = params[1].y;
    if (n >= N) { return; }
    var acc: array<f32, 8>;
    for (var m = 0u; m < MAXM; m++) { acc[m] = 0.0; }
    let row = n * K;
    let srow = (n / bR) * gc;
    for (var k = lid.x; k < K; k += WG) {
        let v = f8(code(row + k)) * s[srow + k / bC];
        for (var m = 0u; m < M; m++) { acc[m] += x[m * K + k] * v; }
    }
    for (var m = 0u; m < MAXM; m++) { partial[m * WG + lid.x] = acc[m]; }
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride = stride / 2u) {
        if (lid.x < stride) {
            for (var m = 0u; m < M; m++) { partial[m * WG + lid.x] += partial[m * WG + lid.x + stride]; }
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        for (var m = 0u; m < M; m++) { out[m * N + n] = partial[m * WG]; }
    }
}

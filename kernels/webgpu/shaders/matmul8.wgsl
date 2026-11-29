// Tiled C[M, N] = A[M, K] . W^T for f32 A and an F8E4M3 row-major weight
// W (N, K), one code per byte, four per u32 word, W[n, k] = f8(code) *
// s[n / bR, k / bC]: prefill-time nn.Linear with FP8 weights (matmul16's
// tiling with the weight tile widened on load).
// params[0]: [M, N, K, bR]; params[1]: [bC, K / bC, 0, 0]
// Dispatch: (ceil(M/16), ceil(N/16), 1)

const TILE: u32 = 16u;

var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;

@group(0) @binding(0) var<storage, read>       a: array<f32>;
@group(0) @binding(1) var<storage, read>       b: array<u32>;
@group(0) @binding(2) var<storage, read>       s: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(0) @binding(4) var<uniform>             params: array<vec4<u32>, 2>;

// E4M3 (bias 7, no infinities, 0x7f / 0xff NaN) to f32, exactly.
fn f8(c: u32) -> f32 {
    let sign = (c & 0x80u) << 24u;
    let e = (c >> 3u) & 0xfu;
    let m = c & 7u;
    if (e == 0u) { return bitcast<f32>(sign | bitcast<u32>(f32(m) * 0.001953125)); }
    if (e == 15u && m == 7u) { return bitcast<f32>(sign | 0x7fc00000u); }
    return bitcast<f32>(sign | ((e + 120u) << 23u) | (m << 20u));
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let M = params[0].x;
    let N = params[0].y;
    let K = params[0].z;
    let bR = params[0].w;
    let bC = params[1].x;
    let gc = params[1].y;

    let row = wid.x * TILE + lid.x;
    let col = wid.y * TILE + lid.y;
    let lx = lid.x;
    let ly = lid.y;

    var acc: f32 = 0.0;
    let numTiles = (K + TILE - 1u) / TILE;

    for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
        let aCol = t * TILE + ly;
        if (row < M && aCol < K) {
            tileA[lx * TILE + ly] = a[row * K + aCol];
        } else {
            tileA[lx * TILE + ly] = 0.0;
        }
        // The B tile is loaded transposed (thread (lx, ly) reads column
        // col = wid.y·16 + ly, k = t·16 + lx).
        let bRow = t * TILE + lx;
        if (bRow < K && col < N) {
            let i = col * K + bRow;
            let c = (b[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
            tileB[lx * TILE + ly] = f8(c) * s[(col / bR) * gc + bRow / bC];
        } else {
            tileB[lx * TILE + ly] = 0.0;
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < TILE; k = k + 1u) {
            acc = acc + tileA[lx * TILE + k] * tileB[k * TILE + ly];
        }
        workgroupBarrier();
    }
    if (row < M && col < N) {
        result[row * N + col] = acc;
    }
}

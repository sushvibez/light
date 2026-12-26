// Tiled C[M, N] = scale * A[M, K] . B[K, N] (* colScale[n]) with F32
// accumulation and output, for strided operands of any storage type read
// as u32 words: 0 f32, 1 bf16, 2 f16, 3 f8 e4m3, 4 i8. Serves
// ops.MatMulMixed (f32 / bf16 / f16 operands, b often nn.Linear's
// transposed weight view), ops.MatMulF8 (scale = aScale * bScale) and
// ops.MatMulInt8 (i8 weight, per-column scales).
// params[0]: [M, N, K, scale bits]
// params[1]: [aMode, aOff, aStride0, aStride1]   (elements)
// params[2]: [bMode, bOff, bStride0, bStride1]
// params[3]: [useColScale, roundA (0 none, 1 bf16, 2 f16), 0, 0]: an f32
// activation against a 16-bit weight is first rounded (nearest even) to the
// weight's type, as the CPU reference and cuBLAS GemmEx do.
// Dispatch: (ceil(M/16), ceil(N/16), 1)

const TILE: u32 = 16u;

var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;

@group(0) @binding(0) var<storage, read>       a: array<u32>;
@group(0) @binding(1) var<storage, read>       b: array<u32>;
@group(0) @binding(2) var<storage, read>       colScale: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(0) @binding(4) var<uniform>             params: array<vec4<u32>, 4>;

fn f8(c: u32) -> f32 {
    let sign = (c & 0x80u) << 24u;
    let e = (c >> 3u) & 0xfu;
    let m = c & 7u;
    if (e == 0u) { return bitcast<f32>(sign | bitcast<u32>(f32(m) * 0.001953125)); }
    if (e == 15u && m == 7u) { return bitcast<f32>(sign | 0x7fc00000u); }
    return bitcast<f32>(sign | ((e + 120u) << 23u) | (m << 20u));
}

fn decode(word: u32, i: u32, mode: u32) -> f32 {
    switch mode {
        case 0u: { return bitcast<f32>(word); }
        case 1u: { return bitcast<f32>(select(word << 16u, word & 0xffff0000u, (i & 1u) == 1u)); }
        case 2u: {
            let v = unpack2x16float(word);
            return select(v.x, v.y, (i & 1u) == 1u);
        }
        case 3u: { return f8((word >> (8u * (i & 3u))) & 0xffu); }
        default: {
            let c = (word >> (8u * (i & 3u))) & 0xffu;
            return f32(i32(c << 24u) >> 24u);
        }
    }
}

fn shiftFor(mode: u32) -> u32 {
    switch mode {
        case 0u: { return 0u; }
        case 1u, 2u: { return 1u; }
        default: { return 2u; }
    }
}

// toBF16 / toF16 round an f32 to the nearest (ties even) bf16 / f16 value.
fn toBF16(v: f32) -> f32 {
    let b = bitcast<u32>(v);
    return bitcast<f32>((b + 0x7fffu + ((b >> 16u) & 1u)) & 0xffff0000u);
}

fn toF16(v: f32) -> f32 {
    let x = abs(v);
    if (x >= 65520.0) { return sign(v) * lightBits(0x7f800000u); }
    if (x < 6.103515625e-05) { // subnormal f16: multiples of 2^-24
        return round(v * 16777216.0) / 16777216.0;
    }
    let b = bitcast<u32>(v);
    return bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
}

fn loadA(i: u32) -> f32 {
    let mode = params[1].x;
    let v = decode(a[i >> shiftFor(mode)], i, mode);
    switch params[3].y {
        case 1u: { return toBF16(v); }
        case 2u: { return toF16(v); }
        default: { return v; }
    }
}

fn loadB(i: u32) -> f32 {
    let mode = params[2].x;
    return decode(b[i >> shiftFor(mode)], i, mode);
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let M = params[0].x;
    let N = params[0].y;
    let K = params[0].z;
    let scale = bitcast<f32>(params[0].w);
    let aOff = params[1].y;
    let as0 = params[1].z;
    let as1 = params[1].w;
    let bOff = params[2].y;
    let bs0 = params[2].z;
    let bs1 = params[2].w;

    let row = wid.x * TILE + lid.x;
    let col = wid.y * TILE + lid.y;
    let lx = lid.x;
    let ly = lid.y;

    var acc: f32 = 0.0;
    let numTiles = (K + TILE - 1u) / TILE;
    for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
        let aCol = t * TILE + ly;
        if (row < M && aCol < K) {
            tileA[lx * TILE + ly] = loadA(aOff + row * as0 + aCol * as1);
        } else {
            tileA[lx * TILE + ly] = 0.0;
        }
        let bRow = t * TILE + lx;
        if (bRow < K && col < N) {
            tileB[lx * TILE + ly] = loadB(bOff + bRow * bs0 + col * bs1);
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
        var v = acc * scale;
        if (params[3].x == 1u) { v = v * colScale[col]; }
        result[row * N + col] = v;
    }
}

fn lightBits(u: u32) -> f32 { return bitcast<f32>(u); }

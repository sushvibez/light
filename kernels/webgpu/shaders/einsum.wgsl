// General einsum contraction (ops.Einsum's plan), f32, up to 4 contiguous
// operands: one thread per output element, looping over the
// whole summation space. A letter's stride in an operand is the sum of the
// strides of every axis it labels (repeated letters: diagonals).
// params[0]: [outN, nOps, nOut, nSum]; params[1]: [sumTotal, nLetters, 0, 0]
// tbl: sizes[nLetters], outIdx[nOut], sumIdx[nSum], stride[op * nLetters + l]

@group(0) @binding(0) var<storage, read>       x0: array<f32>;
@group(0) @binding(1) var<storage, read>       x1: array<f32>;
@group(0) @binding(2) var<storage, read>       x2: array<f32>;
@group(0) @binding(3) var<storage, read>       x3: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<storage, read>       tbl: array<u32>;
@group(0) @binding(6) var<uniform>             params: array<vec4<u32>, 2>;

const Y_STRIDE: u32 = 65535u * 256u;

fn load(op: u32, i: u32) -> f32 {
    switch op {
        case 0u: { return x0[i]; }
        case 1u: { return x1[i]; }
        case 2u: { return x2[i]; }
        default: { return x3[i]; }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x + gid.y * Y_STRIDE;
    let outN = params[0].x;
    if (t >= outN) { return; }
    let nOps = params[0].y;
    let nOut = params[0].z;
    let nSum = params[0].w;
    let sumTotal = params[1].x;
    let nL = params[1].y;
    let oOut = nL;
    let oSum = nL + nOut;
    let oStr = nL + nOut + nSum;

    var base: array<u32, 4>;
    for (var op = 0u; op < 4u; op = op + 1u) { base[op] = 0u; }
    var rem = t;
    for (var q = 0u; q < nOut; q = q + 1u) {
        let l = tbl[oOut + nOut - 1u - q];
        let c = rem % tbl[l];
        rem = rem / tbl[l];
        for (var op = 0u; op < nOps; op = op + 1u) {
            base[op] = base[op] + c * tbl[oStr + op * nL + l];
        }
    }
    var acc: f32 = 0.0;
    for (var sf = 0u; sf < sumTotal; sf = sf + 1u) {
        var off: array<u32, 4>;
        for (var op = 0u; op < 4u; op = op + 1u) { off[op] = base[op]; }
        var r = sf;
        for (var q = 0u; q < nSum; q = q + 1u) {
            let l = tbl[oSum + nSum - 1u - q];
            let c = r % tbl[l];
            r = r / tbl[l];
            for (var op = 0u; op < nOps; op = op + 1u) {
                off[op] = off[op] + c * tbl[oStr + op * nL + l];
            }
        }
        var prod: f32 = 1.0;
        for (var op = 0u; op < nOps; op = op + 1u) {
            prod = prod * load(op, off[op]);
        }
        acc = acc + prod;
    }
    out[t] = acc;
}

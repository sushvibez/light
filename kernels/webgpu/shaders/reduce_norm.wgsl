// L2 / Lp norm over arbitrary axes of a strided f32 tensor, one workgroup
// per output element.
// md: [keptDims[kr], keptStrides[kr], redDims[rr], redStrides[rr]] (i32)
// params:  [op, nOut, kr, rr]   op: 0=l2 (sqrt(sum x^2)) 1=lp ((sum |x|^p)^(1/p))
// params2: [cols, inOffset, bits(p), 0]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read>       md: array<i32>;
@group(0) @binding(3) var<uniform>             params: vec4<u32>;
@group(0) @binding(4) var<uniform>             params2: vec4<u32>;

var<workgroup> shmem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let row = wid.x + wid.y * 65535u;
    if (row >= params.y) { return; }
    let op = params.x;
    let kr = params.z;
    let rr = params.w;
    let cols = params2.x;
    let p = bitcast<f32>(params2.z);
    let tid = lid.x;

    var rem = i32(row);
    var base = i32(params2.y);
    for (var j: u32 = 0u; j < kr; j = j + 1u) {
        let ax = kr - 1u - j;
        let d = md[ax];
        base = base + (rem % d) * md[kr + ax];
        rem = rem / d;
    }
    var acc = 0.0;
    for (var i = tid; i < cols; i = i + 256u) {
        var r2 = i32(i);
        var off = base;
        for (var j: u32 = 0u; j < rr; j = j + 1u) {
            let ax = rr - 1u - j;
            let d = md[2u * kr + ax];
            off = off + (r2 % d) * md[2u * kr + rr + ax];
            r2 = r2 / d;
        }
        let x = input[u32(off)];
        if (op == 0u) {
            acc = acc + x * x;
        } else {
            let xa = abs(x);
            if (xa > 0.0) {
                if (p == 1.0) {
                    acc = acc + xa;
                } else if (p == 2.0) {
                    acc = acc + xa * xa;
                } else {
                    acc = acc + pow(xa, p);
                }
            }
        }
    }
    shmem[tid] = acc;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { shmem[tid] = shmem[tid] + shmem[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let t = shmem[0];
        var r = 0.0;
        if (op == 0u || p == 2.0) {
            r = sqrt(t);
        } else if (p == 1.0) {
            r = t;
        } else if (t > 0.0) {
            r = pow(t, 1.0 / p);
        }
        output[row] = r;
    }
}

// all / any over arbitrary axes of a strided U8 tensor. The U8 output is
// packed four bytes per u32 word; one workgroup per output word reduces its
// four outputs in turn.
// md: [keptDims[kr], keptStrides[kr], redDims[rr], redStrides[rr]] (i32)
// params:  [op, nOut, kr, rr]   op: 0=all 1=any
// params2: [cols, inOffset, 0, 0]

@group(0) @binding(0) var<storage, read>       input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<storage, read>       md: array<i32>;
@group(0) @binding(3) var<uniform>             params: vec4<u32>;
@group(0) @binding(4) var<uniform>             params2: vec4<u32>;

var<workgroup> shmem: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let w = wid.x + wid.y * 65535u;
    let nOut = params.y;
    if (w >= (nOut + 3u) / 4u) { return; }
    let op = params.x;
    let kr = params.z;
    let rr = params.w;
    let cols = params2.x;
    let tid = lid.x;
    var word = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let o = 4u * w + k;
        var acc = 1u - op; // all: 1, any: 0
        if (o < nOut) {
            var rem = i32(o);
            var base = i32(params2.y);
            for (var j: u32 = 0u; j < kr; j = j + 1u) {
                let ax = kr - 1u - j;
                let d = md[ax];
                base = base + (rem % d) * md[kr + ax];
                rem = rem / d;
            }
            for (var i = tid; i < cols; i = i + 256u) {
                var r2 = i32(i);
                var off = base;
                for (var j: u32 = 0u; j < rr; j = j + 1u) {
                    let ax = rr - 1u - j;
                    let d = md[2u * kr + ax];
                    off = off + (r2 % d) * md[2u * kr + rr + ax];
                    r2 = r2 / d;
                }
                let uo = u32(off);
                let v = select(0u, 1u, ((input[uo >> 2u] >> ((uo & 3u) * 8u)) & 255u) != 0u);
                if (op == 0u) { acc = min(acc, v); } else { acc = max(acc, v); }
            }
        }
        shmem[tid] = acc;
        workgroupBarrier();
        for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                if (op == 0u) {
                    shmem[tid] = min(shmem[tid], shmem[tid + s]);
                } else {
                    shmem[tid] = max(shmem[tid], shmem[tid + s]);
                }
            }
            workgroupBarrier();
        }
        if (o < nOut && shmem[0] != 0u) {
            word = word | (1u << (8u * k));
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        output[w] = word;
    }
}

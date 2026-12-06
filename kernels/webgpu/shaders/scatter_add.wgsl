// out[o, k, i] += src[o, j, i] with k = idx[o, j, i] (scatter_add) or idx[j]
// (index_add, params[1].x = 1); I64 indices as word pairs. Duplicates add
// through a compare-and-swap loop on the bits (no float atomics in WGSL).
// Out-of-range indices are skipped.
// params[0]: [n, inner, srcAxis, outAxis]; params[1]: [oneD, 0, 0, 0]

@group(0) @binding(0) var<storage, read>       src: array<f32>;
@group(0) @binding(1) var<storage, read>       indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<atomic<u32>>;
@group(0) @binding(3) var<uniform>             params: array<vec4<u32>, 2>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let si = gid.x + gid.y * Y_STRIDE;
    let p = params[0];
    if (si >= p.x) { return; }
    let inner = p.y;
    let i = si % inner;
    let t = si / inner;
    let j = t % p.z;
    let o = t / p.z;
    var w = si;
    if (params[1].x == 1u) { w = j; }
    let lo = indices[2u * w];
    let hi = indices[2u * w + 1u];
    if (hi != 0u || lo >= p.w) { return; }
    let oi = (o * p.w + lo) * inner + i;
    let v = src[si];
    var old = atomicLoad(&out[oi]);
    loop {
        let r = atomicCompareExchangeWeak(&out[oi], old, bitcast<u32>(bitcast<f32>(old) + v));
        if (r.exchanged) { break; }
        old = r.old_value;
    }
}

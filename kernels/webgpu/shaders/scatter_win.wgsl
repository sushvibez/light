// scatter, pass 1: win[o, idx[o, j, i], i] = max(source index + 1), so that
// the last source in row-major order wins, as on the CPU.
// params[0]: [n, inner, srcAxis, outAxis]; params[1]: unused

@group(0) @binding(0) var<storage, read>       indices: array<u32>;
@group(0) @binding(1) var<storage, read_write> win: array<atomic<u32>>;
@group(0) @binding(2) var<uniform>             params: array<vec4<u32>, 2>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let si = gid.x + gid.y * Y_STRIDE;
    let p = params[0];
    if (si >= p.x) { return; }
    let lo = indices[2u * si];
    let hi = indices[2u * si + 1u];
    if (hi != 0u || lo >= p.w) { return; }
    let t = si / p.y;
    let oi = (t / p.z * p.w + lo) * p.y + si % p.y;
    atomicMax(&win[oi], si + 1u);
}

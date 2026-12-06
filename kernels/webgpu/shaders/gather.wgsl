// gather along an axis: out[o, j, i] = src[o, idx[o, j, i], i] on f32, with
// I64 indices (word pairs). An out-of-range index gathers 0.
// params: [n, inner, idxAxis, srcAxis]

@group(0) @binding(0) var<storage, read>       src: array<f32>;
@group(0) @binding(1) var<storage, read>       indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform>             params: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= params.x) { return; }
    let inner = params.y;
    let i = idx % inner;
    let o = idx / inner / params.z;
    let lo = indices[2u * idx];
    let hi = indices[2u * idx + 1u];
    if (hi != 0u || lo >= params.w) {
        out[idx] = 0.0;
        return;
    }
    out[idx] = src[(o * params.w + lo) * inner + i];
}

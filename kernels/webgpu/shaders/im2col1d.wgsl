// ops.Im2Col1d: out[j·C + c, t] = x[c, start + t + j·dil − pad] (0 outside
// [0, L)), out (k·C, n). params0: [C, L, n, k]; params1: [dil, pad, start, 0].
// One invocation per output element.

@group(0) @binding(0) var<storage, read>       x: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform>             p0: vec4<u32>;
@group(0) @binding(3) var<uniform>             p1: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    let C = p0.x;
    let L = p0.y;
    let n = p0.z;
    if (idx >= C * n * p0.w) { return; }
    let row = idx / n;
    let t = idx % n;
    let j = row / C;
    let c = row % C;
    let pos = i32(p1.z + t + j * p1.x) - i32(p1.y);
    var v = 0.0;
    if (pos >= 0 && pos < i32(L)) {
        v = x[c * L + u32(pos)];
    }
    output[idx] = v;
}

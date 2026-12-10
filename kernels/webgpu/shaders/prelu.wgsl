// PReLU over a contiguous (N, C, inner) view: x where x >= 0, else w[c]·x
// (w[0] for every channel when shared).
// params: [C, inner, shared, 0]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read>       weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform>             params: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= arrayLength(&output)) { return; }
    var c: u32 = 0u;
    if (params.z == 0u) { c = (idx / params.y) % params.x; }
    let v = input[idx];
    output[idx] = select(weight[c] * v, v, v >= 0.0);
}

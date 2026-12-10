// Reflection padding of (N, C, H, W) into (N, C, Ho, Wo): the edge row or
// column is not repeated (PyTorch mode="reflect"; each pad < its axis).
// params0: [H, W, Ho, Wo]
// params1: [left, top, 0, 0]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform>             params0: vec4<u32>;
@group(0) @binding(3) var<uniform>             params1: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

fn reflect_index(i: i32, n: i32) -> u32 {
    var j = i;
    if (j < 0) { j = -j; }
    if (j >= n) { j = 2 * (n - 1) - j; }
    return u32(j);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    let H = params0.x;
    let W = params0.y;
    let Ho = params0.z;
    let Wo = params0.w;
    let x = idx % Wo;
    let t = idx / Wo;
    let y = t % Ho;
    let p = t / Ho;
    if (idx >= arrayLength(&output)) { return; }
    let sy = reflect_index(i32(y) - i32(params1.y), i32(H));
    let sx = reflect_index(i32(x) - i32(params1.x), i32(W));
    output[idx] = input[(p * H + sy) * W + sx];
}

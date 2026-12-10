// Backward warp of (N, C, H, W) by a pixel motion field (N, 2, H, W):
// sample at (x + u, y + v) clamped to the image, bilinear, neighbours past
// the last row or column weighted out (grid_sample, border padding,
// align_corners).
// params: [C, H, W, 0]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read>       flow: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform>             params: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= arrayLength(&output)) { return; }
    let C = params.x;
    let H = params.y;
    let W = params.z;
    let hw = H * W;
    let x = idx % W;
    let y = (idx / W) % H;
    let nc = idx / hw;
    let n = nc / C;
    let f = n * 2u * hw + y * W + x;
    let ix = clamp(f32(x) + flow[f], 0.0, f32(W - 1u));
    let iy = clamp(f32(y) + flow[f + hw], 0.0, f32(H - 1u));
    let x0 = u32(ix);
    let y0 = u32(iy);
    let tx = ix - f32(x0);
    let ty = iy - f32(y0);
    let base = nc * hw;
    var acc = input[base + y0 * W + x0] * ((1.0 - tx) * (1.0 - ty));
    if (x0 + 1u < W) {
        acc += input[base + y0 * W + x0 + 1u] * (tx * (1.0 - ty));
    }
    if (y0 + 1u < H) {
        acc += input[base + (y0 + 1u) * W + x0] * ((1.0 - tx) * ty);
        if (x0 + 1u < W) {
            acc += input[base + (y0 + 1u) * W + x0 + 1u] * (tx * ty);
        }
    }
    output[idx] = acc;
}

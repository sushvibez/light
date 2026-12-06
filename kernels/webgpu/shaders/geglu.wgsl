// Fused GeGLU (ops.GeGLU), f32: x (rows, 2C) contiguous, out (rows, C) =
// hidden * GELU(gate) with the exact (erf) GELU, the expression the
// composed path's gelu_erf (unary.wgsl case 17) and mul use.
// params: [rows * C, C, 0, 0]

@group(0) @binding(0) var<storage, read>       x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform>             params: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

// erf via Abramowitz & Stegun 7.1.26, as unary.wgsl.
fn erf_f32(x: f32) -> f32 {
    let a = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return select(-y, y, x >= 0.0);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= params.x) { return; }
    let C = params.y;
    let r = idx / C;
    let c = idx % C;
    let h = x[r * 2u * C + c];
    let g = x[r * 2u * C + C + c];
    out[idx] = h * (0.5 * g * (1.0 + erf_f32(g * 0.70710678118654752)));
}

// NATTEN-style 3-D neighbourhood attention (ops.NeighborhoodAttention3D):
// one thread per (token, head) of q (B, T, H, W, heads, D), an online
// softmax over the window, D <= 128.
// params[0]: [n = tokens*heads, T, H, W]
// params[1]: [heads, D, kernel_t, kernel_h]
// params[2]: [kernel_w, dil_t, dil_h, dil_w]
// params[3]: [causal bits (t=1, h=2, w=4), scale bits, threads per y row, 0]

@group(0) @binding(0) var<storage, read>       q: array<f32>;
@group(0) @binding(1) var<storage, read>       k: array<f32>;
@group(0) @binding(2) var<storage, read>       v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform>             params: array<vec4<u32>, 4>;

// window returns (start, count, stride) along an axis of length n.
fn na_window(i: u32, n: u32, kernel: u32, dil: u32, causal: bool) -> vec3<u32> {
    let g = i % dil;
    let ig = i / dil;
    if (causal) {
        var s = 0u;
        if (ig + 1u > kernel) { s = ig + 1u - kernel; }
        return vec3<u32>(g + s * dil, ig - s + 1u, dil);
    }
    let ng = (n - g + dil - 1u) / dil;
    var s = 0u;
    if (ig > kernel / 2u) { s = ig - kernel / 2u; }
    s = min(s, ng - kernel);
    return vec3<u32>(g + s * dil, kernel, dil);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p0 = params[0];
    let p1 = params[1];
    let p2 = params[2];
    let p3 = params[3];
    let idx = gid.x + gid.y * p3.z;
    if (idx >= p0.x) { return; }
    let T = p0.y;
    let H = p0.z;
    let W = p0.w;
    let NH = p1.x;
    let D = p1.y;
    let scale = bitcast<f32>(p3.y);
    let h = idx % NH;
    let r = idx / NH;
    let x = r % W;
    let y = (r / W) % H;
    let t = (r / (W * H)) % T;
    let b = r / (W * H * T);
    let wt = na_window(t, T, p1.z, p2.y, (p3.x & 1u) != 0u);
    let wy = na_window(y, H, p1.w, p2.z, (p3.x & 2u) != 0u);
    let wx = na_window(x, W, p2.x, p2.w, (p3.x & 4u) != 0u);
    let tok = NH * D;
    let qo = r * tok + h * D;
    var acc: array<f32, 128>;
    for (var d = 0u; d < D; d++) { acc[d] = 0.0; }
    var m = -3.0e38;
    var l = 0.0;
    for (var it = 0u; it < wt.y; it++) {
        for (var iy = 0u; iy < wy.y; iy++) {
            for (var ix = 0u; ix < wx.y; ix++) {
                let kr = ((b * T + wt.x + it * wt.z) * H + wy.x + iy * wy.z) * W + wx.x + ix * wx.z;
                let ko = kr * tok + h * D;
                var s = 0.0;
                for (var d = 0u; d < D; d++) { s += q[qo + d] * k[ko + d]; }
                s *= scale;
                let mn = max(m, s);
                let corr = exp(m - mn);
                let p = exp(s - mn);
                l = l * corr + p;
                for (var d = 0u; d < D; d++) { acc[d] = acc[d] * corr + p * v[ko + d]; }
                m = mn;
            }
        }
    }
    for (var d = 0u; d < D; d++) { out[qo + d] = acc[d] / l; }
}

// Mamba-1's selective scan with its gate (ops.Mamba.Scan): one thread per
// (batch, channel e) with the state h (N <= 64) in a private array:
//   d = softplus(dt_t + bias);  h <- exp(A[e] d) h + d x_t B_t;  y_t = (h . C_t + D x_t) silu(z_t)
// coef row e = [A[e, 0..N) | dt bias | D].
// params: [B*E, T, E, N], [R, 0, 0, 0]

@group(0) @binding(0) var<storage, read>       xs: array<f32>;
@group(0) @binding(1) var<storage, read>       dts: array<f32>;
@group(0) @binding(2) var<storage, read>       xdbc: array<f32>;
@group(0) @binding(3) var<storage, read>       proj: array<f32>;
@group(0) @binding(4) var<storage, read>       coef: array<f32>;
@group(0) @binding(5) var<storage, read>       st: array<f32>;
@group(0) @binding(6) var<storage, read_write> fin: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform>             params: array<vec4<u32>, 2>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let be = gid.x + gid.y * Y_STRIDE;
    let BE = params[0].x;
    if (be >= BE) { return; }
    let T = params[0].y;
    let E = params[0].z;
    let N = params[0].w;
    let R = params[1].x;
    let W = R + 2u * N;
    let b = be / E;
    let e = be % E;
    let c = e * (N + 2u);
    let bias = coef[c + N];
    let skip = coef[c + N + 1u];
    var h: array<f32, 64>;
    for (var n = 0u; n < N; n++) { h[n] = st[be * N + n]; }
    for (var t = 0u; t < T; t++) {
        let bt = b * T + t;
        let x = xs[bt * E + e];
        let v = dts[bt * E + e] + bias;
        var d = v;
        if (v < 20.0) {
            // log(1 + e^v), without losing small e^v to the 1.
            if (v < -8.0) { let ev = exp(v); d = ev - 0.5 * ev * ev; } else { d = log(1.0 + exp(v)); }
        }
        let u = d * x;
        let row = bt * W + R;
        var y = 0.0;
        for (var n = 0u; n < N; n++) {
            let s = exp(coef[c + n] * d) * h[n] + u * xdbc[row + n];
            h[n] = s;
            y += s * xdbc[row + N + n];
        }
        y += skip * x;
        let z = proj[bt * 2u * E + E + e];
        out[bt * E + e] = y * z / (1.0 + exp(-z));
    }
    for (var n = 0u; n < N; n++) { fin[be * N + n] = h[n]; }
}

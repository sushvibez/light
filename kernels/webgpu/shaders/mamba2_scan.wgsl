// Mamba-2's selective state space recurrence (ops.Mamba2.Scan): per (batch,
// head) with the state S (P x N), for each token t:
//   dt = softplus(dt_t + bias);  S <- exp(a dt) S + (dt x_t) B_t^T;  y_t = S C_t + D x_t
// One workgroup per (b, h); thread p owns row p of S in a private array
// (P, N <= 128); the token's B, C of the head's group are staged in shared memory.
// params: [B*H, T, H, P], [G, N, width of proj, 0]

@group(0) @binding(0) var<storage, read>       xbc: array<f32>;
@group(0) @binding(1) var<storage, read>       proj: array<f32>;
@group(0) @binding(2) var<storage, read>       dtBias: array<f32>;
@group(0) @binding(3) var<storage, read>       negA: array<f32>;
@group(0) @binding(4) var<storage, read>       skip: array<f32>;
@group(0) @binding(5) var<storage, read>       st: array<f32>;
@group(0) @binding(6) var<storage, read_write> fin: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform>             params: array<vec4<u32>, 2>;

var<workgroup> bs: array<f32, 128>;
var<workgroup> cs: array<f32, 128>;
var<workgroup> decay: vec2<f32>; // dt, exp(a dt)

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = wid.x;
    let T = params[0].y;
    let H = params[0].z;
    let P = params[0].w;
    let G = params[1].x;
    let N = params[1].y;
    let W = params[1].z;
    let b = bh / H;
    let h = bh % H;
    let I = H * P;
    let C = I + 2u * G * N;
    let g = h / (H / G);
    let p = lid.x;
    let live = p < P;
    let sBase = (bh * P + p) * N;
    var S: array<f32, 128>;
    for (var n = 0u; n < N; n++) {
        if (live) { S[n] = st[sBase + n]; } else { S[n] = 0.0; }
    }
    for (var t = 0u; t < T; t++) {
        let bt = b * T + t;
        let row = bt * C;
        if (p < N) {
            bs[p] = xbc[row + I + g * N + p];
            cs[p] = xbc[row + I + (G + g) * N + p];
        }
        if (p == 0u) {
            let x = proj[bt * W + I + C + h] + dtBias[h];
            var d = x;
            if (x < 20.0) {
                // log(1 + e^x), without losing small e^x to the 1.
                if (x < -8.0) { let e = exp(x); d = e - 0.5 * e * e; } else { d = log(1.0 + exp(x)); }
            }
            decay = vec2<f32>(d, exp(negA[h] * d));
        }
        workgroupBarrier();
        if (live) {
            let x = xbc[row + h * P + p];
            let u = x * decay.x;
            var y = 0.0;
            for (var n = 0u; n < N; n++) {
                let s = S[n] * decay.y + u * bs[n];
                S[n] = s;
                y += s * cs[n];
            }
            out[bt * I + h * P + p] = y + skip[h] * x;
        }
        workgroupBarrier(); // bs / cs are rewritten for the next token
    }
    if (live) {
        for (var n = 0u; n < N; n++) { fin[sBase + n] = S[n]; }
    }
}

// RWKV v5 / v6 WKV (ops.WKV): per (batch, head), state s (N x N, row j a
// key channel, column i a value channel), for each token t:
//   y_t[i] = sum_j r_t[j] (u[j] k_t[j] v_t[i] + s[j, i]);  s[j, i] <- exp(-exp(w_t[j])) s[j, i] + k_t[j] v_t[i]
// One workgroup per (b, h); thread i owns column i of s in a private array
// (N <= 64); r, k and the decay of the current token are staged in shared
// memory. A static w (v5) is (C,), else (B, T, C).
// params: [B*H, T, H, N | static << 8]

@group(0) @binding(0) var<storage, read>       r: array<f32>;
@group(0) @binding(1) var<storage, read>       k: array<f32>;
@group(0) @binding(2) var<storage, read>       v: array<f32>;
@group(0) @binding(3) var<storage, read>       w: array<f32>;
@group(0) @binding(4) var<storage, read>       u: array<f32>;
@group(0) @binding(5) var<storage, read>       st: array<f32>;
@group(0) @binding(6) var<storage, read_write> fin: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform>             params: vec4<u32>;

var<workgroup> rs: array<f32, 64>;
var<workgroup> ks: array<f32, 64>;
var<workgroup> ds: array<f32, 64>;
var<workgroup> us: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = wid.x;
    let T = params.y;
    let H = params.z;
    let N = params.w & 0xFFu;
    let isStatic = (params.w >> 8u) != 0u;
    let C = H * N;
    let b = bh / H;
    let h = bh % H;
    let i = lid.x;
    let live = i < N;
    let sBase = bh * N * N;
    var s: array<f32, 64>;
    for (var j = 0u; j < N; j++) {
        if (live) { s[j] = st[sBase + j * N + i]; } else { s[j] = 0.0; }
    }
    if (live) {
        us[i] = u[h * N + i];
        if (isStatic) { ds[i] = exp(-exp(w[h * N + i])); }
    }
    for (var t = 0u; t < T; t++) {
        let base = (b * T + t) * C + h * N;
        workgroupBarrier();
        if (live) {
            rs[i] = r[base + i];
            ks[i] = k[base + i];
            if (!isStatic) { ds[i] = exp(-exp(w[base + i])); }
        }
        workgroupBarrier();
        if (live) {
            let vi = v[base + i];
            var y = 0.0;
            for (var j = 0u; j < N; j++) {
                let kv = ks[j] * vi;
                y += rs[j] * (us[j] * kv + s[j]);
                s[j] = s[j] * ds[j] + kv;
            }
            out[base + i] = y;
        }
    }
    if (live) {
        for (var j = 0u; j < N; j++) { fin[sBase + j * N + i] = s[j]; }
    }
}

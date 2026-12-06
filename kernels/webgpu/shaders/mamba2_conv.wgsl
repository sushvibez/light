// Mamba-2's causal depthwise convolution with SiLU (ops.Mamba2.Conv):
//   out[b, t, c] = silu(bias[c] + sum_j w[c, j] x[b, t-P+j, c]),  P = K-1,
// where x is proj's channels [off, off+C) and x at negative times comes from
// state (B, C, P). Threads [0, B*T*C) write out; the next B*C*P write the
// new state, final[b, c, i] = x[b, T-P+i, c].
// params[0]: [B*T*C, B*C*P, T, W]; params[1]: [C, K, off, 0]

@group(0) @binding(0) var<storage, read>       proj: array<f32>;
@group(0) @binding(1) var<storage, read>       w: array<f32>;
@group(0) @binding(2) var<storage, read>       bias: array<f32>;
@group(0) @binding(3) var<storage, read>       state: array<f32>;
@group(0) @binding(4) var<storage, read_write> final_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform>             params: array<vec4<u32>, 2>;

const Y_STRIDE: u32 = 65535u * 256u;

// x at batch b, time i (may be negative: the state), channel c.
fn x_at(b: u32, i: i32, c: u32, T: u32, W: u32, C: u32, P: u32, off: u32) -> f32 {
    if (i < 0) {
        return state[(b * C + c) * P + u32(i32(P) + i)];
    }
    return proj[(b * T + u32(i)) * W + off + c];
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    let p0 = params[0];
    let p1 = params[1];
    let T = p0.z;
    let W = p0.w;
    let C = p1.x;
    let K = p1.y;
    let off = p1.z;
    let P = K - 1u;
    if (idx < p0.x) {
        let c = idx % C;
        let bt = idx / C;
        let t = bt % T;
        let b = bt / T;
        var acc = bias[c];
        for (var j = 0u; j < K; j++) {
            acc += w[c * K + j] * x_at(b, i32(t) - i32(P) + i32(j), c, T, W, C, P, off);
        }
        out[idx] = acc / (1.0 + exp(-acc));
        return;
    }
    let s = idx - p0.x;
    if (s >= p0.y) { return; }
    let i = s % P;
    let bc = s / P;
    let c = bc % C;
    let b = bc / C;
    final_state[s] = x_at(b, i32(T) - i32(P) + i32(i), c, T, W, C, P, off);
}

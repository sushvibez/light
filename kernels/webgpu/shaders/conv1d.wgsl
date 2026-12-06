// 1-D convolution on f32, one thread per output (n, co, o):
//   out[n, co, o] = bias[co] + sum_ci sum_k in[n, ci, o*stride - pad + k] * w[co, ci, k]
// params[0]: [N*Cout*Lout, Cin, L, Cout]; params[1]: [kL, stride, pad, Lout];
// params[2]: [hasBias, 0, 0, 0]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read>       w: array<f32>;
@group(0) @binding(2) var<storage, read>       bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform>             params: array<vec4<u32>, 3>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    let p0 = params[0];
    let p1 = params[1];
    if (idx >= p0.x) { return; }
    let Cin = p0.y;
    let L = i32(p0.z);
    let Cout = p0.w;
    let kL = p1.x;
    let Lout = p1.w;
    let o = idx % Lout;
    let co = (idx / Lout) % Cout;
    let n = idx / Lout / Cout;
    var acc = 0.0;
    if (params[2].x == 1u) { acc = bias[co]; }
    let start = i32(o * p1.y) - i32(p1.z);
    for (var ci = 0u; ci < Cin; ci++) {
        let ib = (n * Cin + ci) * u32(L);
        let wb = (co * Cin + ci) * kL;
        for (var k = 0u; k < kL; k++) {
            let pos = start + i32(k);
            if (pos < 0 || pos >= L) { continue; }
            acc += input[ib + u32(pos)] * w[wb + k];
        }
    }
    out[idx] = acc;
}

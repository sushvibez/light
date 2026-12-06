// Transposed 2-D convolution on f32, one thread per output pixel, gathering
// every (input pixel, tap) pair that maps onto it:
//   oh = ih*sH - pH + ky*dH  <=>  ih = (oh + pH - ky*dH) / sH when divisible
// weight (Cin, Cout/g, kH, kW); output channel co is in group co / (Cout/g).
// params[0]: [n, Cin, H, W]; params[1]: [CoutG, kH, kW, Cout];
// params[2]: [Hout, Wout, sH, sW]; params[3]: [pH, pW, dH, dW];
// params[4]: [CinG, hasBias, 0, 0]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read>       w: array<f32>;
@group(0) @binding(2) var<storage, read>       bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform>             params: array<vec4<u32>, 5>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    let p0 = params[0];
    let p1 = params[1];
    let p2 = params[2];
    let p3 = params[3];
    if (idx >= p0.x) { return; }
    let Cin = p0.y;
    let H = i32(p0.z);
    let W = i32(p0.w);
    let CoutG = p1.x;
    let kH = p1.y;
    let kW = p1.z;
    let Cout = p1.w;
    let Hout = p2.x;
    let Wout = p2.y;
    let sH = i32(p2.z);
    let sW = i32(p2.w);
    let CinG = params[4].x;
    let ow = idx % Wout;
    let oh = (idx / Wout) % Hout;
    let co = (idx / Wout / Hout) % Cout;
    let n = idx / Wout / Hout / Cout;
    let g = co / CoutG;
    let cog = co % CoutG;
    var acc = 0.0;
    if (params[4].y == 1u) { acc = bias[co]; }
    for (var ky = 0u; ky < kH; ky++) {
        let num = i32(oh) + i32(p3.x) - i32(ky * p3.z);
        if (num < 0 || num % sH != 0) { continue; }
        let ih = num / sH;
        if (ih >= H) { continue; }
        for (var kx = 0u; kx < kW; kx++) {
            let numw = i32(ow) + i32(p3.y) - i32(kx * p3.w);
            if (numw < 0 || numw % sW != 0) { continue; }
            let iw = numw / sW;
            if (iw >= W) { continue; }
            for (var cig = 0u; cig < CinG; cig++) {
                let ci = g * CinG + cig;
                acc += input[((n * Cin + ci) * u32(H) + u32(ih)) * u32(W) + u32(iw)] *
                    w[((ci * CoutG + cog) * kH + ky) * kW + kx];
            }
        }
    }
    out[idx] = acc;
}

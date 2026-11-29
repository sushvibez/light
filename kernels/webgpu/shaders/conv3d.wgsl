// Direct 3-D convolution (cross-correlation), one thread per output element.
// params0: [N, Cin, Cout, D]
// params1: [H, W, kD, kH]
// params2: [kW, sD, sH, sW]
// params3: [pD, pH, pW, Dout]
// params4: [Hout, Wout, hasBias, 0]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read>       weight: array<f32>;
@group(0) @binding(2) var<storage, read>       bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform>             params0: vec4<u32>;
@group(0) @binding(5) var<uniform>             params1: vec4<u32>;
@group(0) @binding(6) var<uniform>             params2: vec4<u32>;
@group(0) @binding(7) var<uniform>             params3: vec4<u32>;
@group(0) @binding(8) var<uniform>             params4: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    let N = params0.x;
    let Cin = params0.y;
    let Cout = params0.z;
    let D = params0.w;
    let H = params1.x;
    let W = params1.y;
    let kD = params1.z;
    let kH = params1.w;
    let kW = params2.x;
    let sD = params2.y;
    let sH = params2.z;
    let sW = params2.w;
    let pD = params3.x;
    let pH = params3.y;
    let pW = params3.z;
    let Dout = params3.w;
    let Hout = params4.x;
    let Wout = params4.y;
    let hasBias = params4.z;

    let total = N * Cout * Dout * Hout * Wout;
    if (idx >= total) { return; }

    let ow = idx % Wout;
    let t1 = idx / Wout;
    let oh = t1 % Hout;
    let t2 = t1 / Hout;
    let od = t2 % Dout;
    let t3 = t2 / Dout;
    let oc = t3 % Cout;
    let n = t3 / Cout;

    // Clip the kernel window to the input once instead of testing every tap.
    let z0 = i32(od * sD) - i32(pD);
    let y0 = i32(oh * sH) - i32(pH);
    let x0 = i32(ow * sW) - i32(pW);
    let kd0 = u32(max(0, -z0));
    let kd1 = u32(clamp(i32(D) - z0, 0, i32(kD)));
    let kh0 = u32(max(0, -y0));
    let kh1 = u32(clamp(i32(H) - y0, 0, i32(kH)));
    let kw0 = u32(max(0, -x0));
    let kw1 = u32(clamp(i32(W) - x0, 0, i32(kW)));

    let HW = H * W;
    var sum: f32 = 0.0;
    for (var ic: u32 = 0u; ic < Cin; ic = ic + 1u) {
        let inBase = (n * Cin + ic) * D * HW;
        let wBase = (oc * Cin + ic) * kD * kH * kW;
        for (var kd: u32 = kd0; kd < kd1; kd = kd + 1u) {
            let iz = u32(z0 + i32(kd));
            for (var kh: u32 = kh0; kh < kh1; kh = kh + 1u) {
                let row = inBase + iz * HW + u32(y0 + i32(kh)) * W;
                let wRow = wBase + (kd * kH + kh) * kW;
                for (var kw: u32 = kw0; kw < kw1; kw = kw + 1u) {
                    sum = sum + input[row + u32(x0 + i32(kw))] * weight[wRow + kw];
                }
            }
        }
    }
    if (hasBias != 0u) {
        sum = sum + bias[oc];
    }
    output[idx] = sum;
}

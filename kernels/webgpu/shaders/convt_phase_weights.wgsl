// Weights of a stride-s transposed conv as s*s phase convolutions (see
// convTransposeTiled): out[n, co, s*q + ry, s*qx + rx] is a stride-1 conv
// of the input with weight
//   W'[(co*s + ry)*s + rx, ci, a, b] = w[ci, co, ky, kx],
//   ky = ry + pH - s*(a + T0h), kx = rx + pW - s*(b + T0w) (0 outside the kernel).
// One thread per element of W'.
// P[0] = Cin, Cout, kH, kW; P[1] = s, pH, pW, total; P[2] = KH', KW', T0h, T0w (i32)

@group(0) @binding(0) var<storage, read>       w: array<f32>;
@group(0) @binding(1) var<storage, read_write> wp: array<f32>;
@group(0) @binding(2) var<uniform>             P: array<vec4<u32>, 3>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= P[1].w) { return; }
    let Cin = P[0].x;
    let Cout = P[0].y;
    let kH = i32(P[0].z);
    let kW = i32(P[0].w);
    let s = P[1].x;
    let KHp = P[2].x;
    let KWp = P[2].y;
    let b = idx % KWp;
    let a = (idx / KWp) % KHp;
    let ci = (idx / (KWp * KHp)) % Cin;
    let v = idx / (KWp * KHp * Cin);
    let rx = v % s;
    let ry = (v / s) % s;
    let co = v / (s * s);
    let ky = i32(ry) + i32(P[1].y) - i32(s) * (i32(a) + bitcast<i32>(P[2].z));
    let kx = i32(rx) + i32(P[1].z) - i32(s) * (i32(b) + bitcast<i32>(P[2].w));
    var val = 0.0;
    if (co < Cout && ky >= 0 && ky < kH && kx >= 0 && kx < kW) {
        val = w[((ci * Cout + co) * u32(kH) + u32(ky)) * u32(kW) + u32(kx)];
    }
    wp[idx] = val;
}

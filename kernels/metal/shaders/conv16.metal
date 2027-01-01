// BF16 / F16 direct conv3d (cross-correlation): convnd.metal's conv3d with
// input, weight and bias read through dtype code c (f16util.metal), f32
// accumulation and one rounding of each output, as the CPU's conv3dHalf.
// One thread per output element. Library conv16 is common.metal +
// f16util.metal + this file.

struct Conv3dXParams {
    uint N, Cin, Cout, D;
    uint H, W, kD, kH;
    uint kW, sD, sH, sW;
    uint pD, pH, pW, Dout;
    uint Hout, Wout, hasBias, n;
    uint c, pad0, pad1, pad2;
};

kernel void conv3dx(device const uchar* in [[buffer(0)]],
                    device const uchar* w [[buffer(1)]],
                    device const uchar* bias [[buffer(2)]],
                    device uchar* out [[buffer(3)]],
                    constant Conv3dXParams& p [[buffer(4)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    uint c = p.c;
    uint ow = i % p.Wout;
    uint t1 = i / p.Wout;
    uint oh = t1 % p.Hout;
    uint t2 = t1 / p.Hout;
    uint od = t2 % p.Dout;
    uint t3 = t2 / p.Dout;
    uint oc = t3 % p.Cout;
    uint n = t3 / p.Cout;
    int z0 = int(od * p.sD) - int(p.pD);
    int y0 = int(oh * p.sH) - int(p.pH);
    int x0 = int(ow * p.sW) - int(p.pW);
    uint kd0 = uint(max(0, -z0));
    uint kd1 = uint(clamp(int(p.D) - z0, 0, int(p.kD)));
    uint kh0 = uint(max(0, -y0));
    uint kh1 = uint(clamp(int(p.H) - y0, 0, int(p.kH)));
    uint kw0 = uint(max(0, -x0));
    uint kw1 = uint(clamp(int(p.W) - x0, 0, int(p.kW)));
    ulong HW = ulong(p.H) * p.W;
    float sum = 0.0f;
    for (uint ic = 0; ic < p.Cin; ic++) {
        ulong xb = (ulong(n) * p.Cin + ic) * p.D * HW;
        ulong wb = (ulong(oc) * p.Cin + ic) * p.kD * p.kH * p.kW;
        for (uint kd = kd0; kd < kd1; kd++) {
            ulong plane = xb + ulong(z0 + int(kd)) * HW;
            for (uint kh = kh0; kh < kh1; kh++) {
                ulong xr = plane + ulong(y0 + int(kh)) * p.W;
                ulong wr = wb + (kd * p.kH + kh) * p.kW;
                for (uint kw = kw0; kw < kw1; kw++) {
                    sum += ldx(in, xr + ulong(x0 + int(kw)), c) * ldx(w, wr + kw, c);
                }
            }
        }
    }
    if (p.hasBias != 0) { sum += ldx(bias, oc, c); }
    stx(out, i, sum, c);
}

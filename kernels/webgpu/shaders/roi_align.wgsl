// torchvision.ops.roi_align (ops.RoIAlign): one invocation per output
// element (k, c, ph, pw) of (K, C, PH, PW); rois are (K, 5) rows (batch,
// x1, y1, x2, y2). Same F32 steps as torchvision's CPU kernel.
// params: [C, H, W, PH], [PW, sampling (0: adaptive), aligned, spatial_scale bits]

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read>       rois: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform>             params: array<vec4<u32>, 2>;

const Y_STRIDE: u32 = 65535u * 256u;

fn sample_at(base: u32, H: u32, W: u32, yin: f32, xin: f32) -> f32 {
    var y = yin;
    var x = xin;
    if (y < -1.0 || y > f32(H) || x < -1.0 || x > f32(W)) { return 0.0; }
    y = max(y, 0.0);
    x = max(x, 0.0);
    var yl = u32(y);
    var xl = u32(x);
    var yh: u32;
    var xh: u32;
    if (yl >= H - 1u) {
        yl = H - 1u;
        yh = yl;
        y = f32(yl);
    } else {
        yh = yl + 1u;
    }
    if (xl >= W - 1u) {
        xl = W - 1u;
        xh = xl;
        x = f32(xl);
    } else {
        xh = xl + 1u;
    }
    let ly = y - f32(yl);
    let lx = x - f32(xl);
    let hy = 1.0 - ly;
    let hx = 1.0 - lx;
    return hy * hx * input[base + yl * W + xl] + hy * lx * input[base + yl * W + xh]
        + ly * hx * input[base + yh * W + xl] + ly * lx * input[base + yh * W + xh];
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= arrayLength(&output)) { return; }
    let C = params[0].x;
    let H = params[0].y;
    let W = params[0].z;
    let PH = params[0].w;
    let PW = params[1].x;
    let sampling = params[1].y;
    let aligned = params[1].z != 0u;
    let scale = bitcast<f32>(params[1].w);

    let pw = idx % PW;
    let ph = (idx / PW) % PH;
    let c = (idx / (PW * PH)) % C;
    let k = idx / (PW * PH * C);

    let b = u32(rois[5u * k]);
    var offset = 0.0;
    if (aligned) { offset = 0.5; }
    let sw = rois[5u * k + 1u] * scale - offset;
    let sh = rois[5u * k + 2u] * scale - offset;
    var rw = rois[5u * k + 3u] * scale - offset - sw;
    var rh = rois[5u * k + 4u] * scale - offset - sh;
    if (!aligned) {
        rw = max(rw, 1.0);
        rh = max(rh, 1.0);
    }
    let bh = rh / f32(PH);
    let bw = rw / f32(PW);
    var gh = sampling;
    var gw = sampling;
    if (sampling == 0u) {
        gh = u32(ceil(rh / f32(PH)));
        gw = u32(ceil(rw / f32(PW)));
    }
    let count = f32(max(gh * gw, 1u));
    let base = (b * C + c) * H * W;
    var v = 0.0;
    for (var iy = 0u; iy < gh; iy = iy + 1u) {
        let y = sh + f32(ph) * bh + (f32(iy) + 0.5) * bh / f32(gh);
        for (var ix = 0u; ix < gw; ix = ix + 1u) {
            let x = sw + f32(pw) * bw + (f32(ix) + 0.5) * bw / f32(gw);
            v = v + sample_at(base, H, W, y, x);
        }
    }
    output[idx] = v / count;
}

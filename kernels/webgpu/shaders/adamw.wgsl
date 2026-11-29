// Fused AdamW update (ops.AdamWUpdate): parameter, gradient and both
// moments updated in place, one invocation per element, in the order of the
// CPU fused path (training/adamw.go). WGSL leaves division / sqrt accuracy
// and multiply-add contraction to the implementation; every product goes
// through rounded(), an integer xor with a uniform that is always 0, which
// the compiler cannot see through, so it is not fused into the following add
// (the moments' cancellation would otherwise amplify the difference). The
// results agree with the CPU to rounding of the division and square root.

struct Params {
    n: u32,      // elements in this dispatch
    wd: u32,     // weight decay on
    never: u32,  // always 0 (see rounded)
    _p1: u32,
    b1: f32, b2: f32, omb1: f32, omb2: f32,
    bc1: f32, bc2: f32, eps: f32, lr: f32,
    decay: f32, _f0: f32, _f1: f32, _f2: f32,
};

@group(0) @binding(0) var<storage, read_write> p: array<f32>;
@group(0) @binding(1) var<storage, read>       g: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<uniform>             prm: Params;

const Y_STRIDE: u32 = 65535u * 256u;

// rounded returns x (prm.never is 0) through an integer xor the compiler
// cannot fold: an opaque use of the product.
fn rounded(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ prm.never); }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * Y_STRIDE;
    if (i >= prm.n) { return; }
    let gi = g[i];
    let mi = rounded(m[i] * prm.b1) + rounded(gi * prm.omb1);
    let vi = rounded(v[i] * prm.b2) + rounded(rounded(gi * gi) * prm.omb2);
    m[i] = mi;
    v[i] = vi;
    let den = sqrt(vi / prm.bc2) + prm.eps;
    let step = (mi / prm.bc1) / den;
    var pi = p[i];
    if (prm.wd != 0u) { pi = rounded(pi * prm.decay); }
    p[i] = pi - rounded(step * prm.lr);
}

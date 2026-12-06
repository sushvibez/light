// argmax / argmin (I64 output) and cumsum / cumprod along one axis of a
// contiguous tensor seen as [outer, axis, inner]; one invocation per
// (outer, inner) walks the axis. Values are raw u32 words.
// params:  [op, n = outer*inner, axis, inner]
//          op: 0=argmax 1=argmin 2=cumsum 3=cumprod
// params2: [dt, inOffset (elements), 0, 0]   dt: 0=f32 1=i32 3=i64
// argmax / argmin keep the first index on ties (strict comparison).

@group(0) @binding(0) var<storage, read>       input: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform>             params: vec4<u32>;
@group(0) @binding(3) var<uniform>             params2: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

fn load(dt: u32, i: u32) -> vec2<u32> {
    if (dt == 3u) { return vec2<u32>(input[2u * i], input[2u * i + 1u]); }
    return vec2<u32>(input[i], 0u);
}

fn store(dt: u32, i: u32, v: vec2<u32>) {
    if (dt == 3u) {
        out[2u * i] = v.x;
        out[2u * i + 1u] = v.y;
    } else {
        out[i] = v.x;
    }
}

// better: strict x > y (gt) or x < y. If-chains with a final return: FXC
// (D3D12) rejects a switch whose cases all return.
fn better(dt: u32, gt: bool, x: vec2<u32>, y: vec2<u32>) -> bool {
    if (dt == 0u) {
        let fx = bitcast<f32>(x.x);
        let fy = bitcast<f32>(y.x);
        return select((fx < fy), (fx > fy), gt);
    }
    if (dt == 1u) {
        let ix = bitcast<i32>(x.x);
        let iy = bitcast<i32>(y.x);
        return select((ix < iy), (ix > iy), gt);
    }
    let hx = bitcast<i32>(x.y);
    let hy = bitcast<i32>(y.y);
    if (hx != hy) { return select((hx < hy), (hx > hy), gt); }
    return select((x.x < y.x), (x.x > y.x), gt);
}

// mul32 returns the full 64-bit product of two u32 as (lo, hi).
fn mul32(x: u32, y: u32) -> vec2<u32> {
    let x0 = x & 0xffffu;
    let x1 = x >> 16u;
    let y0 = y & 0xffffu;
    let y1 = y >> 16u;
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let p11 = x1 * y1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn combine(dt: u32, prod: bool, x: vec2<u32>, y: vec2<u32>) -> vec2<u32> {
    if (dt == 0u) {
        let fx = bitcast<f32>(x.x);
        let fy = bitcast<f32>(y.x);
        return vec2<u32>(bitcast<u32>(select(fx + fy, fx * fy, prod)), 0u);
    }
    if (dt == 1u) {
        let ix = bitcast<i32>(x.x);
        let iy = bitcast<i32>(y.x);
        return vec2<u32>(bitcast<u32>(select(ix + iy, ix * iy, prod)), 0u);
    }
    if (prod) {
        let l = mul32(x.x, y.x);
        return vec2<u32>(l.x, l.y + x.x * y.y + x.y * y.x);
    }
    let lo = x.x + y.x;
    let carry = select(0u, 1u, (lo < x.x));
    return vec2<u32>(lo, x.y + y.y + carry);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x + gid.y * Y_STRIDE;
    if (t >= params.y) { return; }
    let op = params.x;
    let axis = params.z;
    let inner = params.w;
    let dt = params2.x;
    let o = t / inner;
    let k = t % inner;
    let base = o * axis * inner + k;
    let src = params2.y + base;
    if (op < 2u) {
        var best = load(dt, src);
        var bi = 0u;
        for (var j: u32 = 1u; j < axis; j = j + 1u) {
            let v = load(dt, src + j * inner);
            if (better(dt, op == 0u, v, best)) {
                best = v;
                bi = j;
            }
        }
        out[2u * t] = bi;
        out[2u * t + 1u] = 0u;
        return;
    }
    let prod = op == 3u;
    var acc = vec2<u32>(0u, 0u);
    if (prod) {
        acc = vec2<u32>(select(1u, bitcast<u32>(1.0), dt == 0u), 0u);
    }
    for (var j: u32 = 0u; j < axis; j = j + 1u) {
        acc = combine(dt, prod, acc, load(dt, src + j * inner));
        store(dt, base + j * inner, acc);
    }
}

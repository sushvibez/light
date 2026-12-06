// Broadcast / strided comparison and logical ops with a U8 (0/1) output.
// The output is packed four bytes per u32 word; one invocation writes one
// whole word (elements 4w .. 4w+3), so there are no write races.
// shp: [dims[rank], aStrides[rank], bStrides[rank]] (i32, element units)
// params:  [op, n (output elements), rank, dt]
// params2: [aOffset, bOffset, 0, 0] (element offsets)
// op: 0=lt 1=le 2=gt 3=ge 4=eq 5=ne 6=logical_and 7=logical_or 8=logical_not(a)
// dt: 0=f32 1=i32 2=u32 3=i64 4=u8 (inputs read as raw u32 words)

@group(0) @binding(0) var<storage, read>       a: array<u32>;
@group(0) @binding(1) var<storage, read>       b: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read>       shp: array<i32>;
@group(0) @binding(4) var<uniform>             params: vec4<u32>;
@group(0) @binding(5) var<uniform>             params2: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

fn load_a(dt: u32, off: u32) -> vec2<u32> {
    switch dt {
        case 3u: { return vec2<u32>(a[2u * off], a[2u * off + 1u]); }
        case 4u: { return vec2<u32>((a[off >> 2u] >> ((off & 3u) * 8u)) & 255u, 0u); }
        default: { return vec2<u32>(a[off], 0u); }
    }
}

fn load_b(dt: u32, off: u32) -> vec2<u32> {
    switch dt {
        case 3u: { return vec2<u32>(b[2u * off], b[2u * off + 1u]); }
        case 4u: { return vec2<u32>((b[off >> 2u] >> ((off & 3u) * 8u)) & 255u, 0u); }
        default: { return vec2<u32>(b[off], 0u); }
    }
}

// rel returns (x < y, x == y, x > y); all false when a float is NaN.
fn rel(dt: u32, x: vec2<u32>, y: vec2<u32>) -> vec3<bool> {
    switch dt {
        case 0u: {
            let fx = bitcast<f32>(x.x);
            let fy = bitcast<f32>(y.x);
            return vec3<bool>((fx < fy), (fx == fy), (fx > fy));
        }
        case 1u: {
            let ix = bitcast<i32>(x.x);
            let iy = bitcast<i32>(y.x);
            return vec3<bool>((ix < iy), (ix == iy), (ix > iy));
        }
        case 3u: {
            let hx = bitcast<i32>(x.y);
            let hy = bitcast<i32>(y.y);
            if (hx != hy) { return vec3<bool>((hx < hy), false, (hx > hy)); }
            return vec3<bool>((x.x < y.x), (x.x == y.x), (x.x > y.x));
        }
        default: { return vec3<bool>((x.x < y.x), (x.x == y.x), (x.x > y.x)); }
    }
}

fn apply(op: u32, dt: u32, x: vec2<u32>, y: vec2<u32>) -> bool {
    switch op {
        case 6u: { return x.x != 0u && y.x != 0u; }
        case 7u: { return x.x != 0u || y.x != 0u; }
        case 8u: { return x.x == 0u; }
        default: {}
    }
    let r = rel(dt, x, y);
    switch op {
        case 0u: { return r.x; }
        case 1u: { return r.x || r.y; }
        case 2u: { return r.z; }
        case 3u: { return r.z || r.y; }
        case 4u: { return r.y; }
        default: { return !r.y; }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x + gid.y * Y_STRIDE;
    let n = params.y;
    if (w >= (n + 3u) / 4u) { return; }
    let op = params.x;
    let rank = params.z;
    let dt = params.w;
    var word = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx = 4u * w + k;
        if (idx >= n) { break; }
        var rem = i32(idx);
        var aOff = i32(params2.x);
        var bOff = i32(params2.y);
        for (var j: u32 = 0u; j < rank; j = j + 1u) {
            let ax = rank - 1u - j;
            let d = shp[ax];
            let c = rem % d;
            rem = rem / d;
            aOff = aOff + c * shp[rank + ax];
            bOff = bOff + c * shp[2u * rank + ax];
        }
        if (apply(op, dt, load_a(dt, u32(aOff)), load_b(dt, u32(bOff)))) {
            word = word | (1u << (8u * k));
        }
    }
    out[w] = word;
}

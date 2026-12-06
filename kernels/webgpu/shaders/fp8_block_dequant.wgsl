// Block-scaled F8E4M3 dequantize: out[r, c] = f8(w[r, c]) * s[r / bR, c / bC],
// the codes one per byte (four per word, from byte offset woff), formed in
// f32 and written as f32 (mode 0, a thread per element) or BF16 rounded to
// nearest even (mode 1, a thread per output word of two elements).
// params[0]: [threads, C, bR, bC]; params[1]: [C / bC, woff, mode, 0]

@group(0) @binding(0) var<storage, read>       w: array<u32>;
@group(0) @binding(1) var<storage, read>       s: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<uniform>             params: array<vec4<u32>, 2>;

const Y_STRIDE: u32 = 65535u * 256u;

// E4M3 (bias 7, no infinities, 0x7f / 0xff NaN) to f32, exactly.
fn f8(c: u32) -> f32 {
    let sign = (c & 0x80u) << 24u;
    let e = (c >> 3u) & 0xfu;
    let m = c & 7u;
    if (e == 0u) { return bitcast<f32>(sign | bitcast<u32>(f32(m) * 0.001953125)); }
    if (e == 15u && m == 7u) { return bitcast<f32>(sign | 0x7fc00000u); }
    return bitcast<f32>(sign | ((e + 120u) << 23u) | (m << 20u));
}

fn bf16_bits(x: u32) -> u32 {
    if ((x & 0x7fffffffu) > 0x7f800000u) { return (x >> 16u) | 0x40u; } // quiet NaN
    let lsb = (x >> 16u) & 1u;
    return (x + 0x7fffu + lsb) >> 16u;
}

// value of element e = r*C + c.
fn value(e: u32) -> f32 {
    let p0 = params[0];
    let p1 = params[1];
    let i = p1.y + e;
    let code = (w[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
    let r = e / p0.y;
    let c = e % p0.y;
    return f8(code) * s[(r / p0.z) * p1.x + c / p0.w];
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= params[0].x) { return; }
    if (params[1].z == 0u) {
        out[idx] = bitcast<u32>(value(idx));
        return;
    }
    let a = bf16_bits(bitcast<u32>(value(2u * idx)));
    let b = bf16_bits(bitcast<u32>(value(2u * idx + 1u)));
    out[idx] = a | (b << 16u);
}

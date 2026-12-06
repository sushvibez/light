// Index-remapping copies on contiguous f32: out[i] = in[src(i)] or 0.
// p.a: [mode, len, x, y]   p.b: [z, w, u, v]
// mode 0 flip:    x = rank; shp = [dims[rank], flip flags[rank]]
// mode 1 roll:    x = size of the rolled axis, y = inner, z = shift in [0, size)
// mode 2 tril, 3 triu: x = rows, y = cols, z = k (i32 bits)
// mode 4 dropout: z, w = seed (lo, hi), u = p (f32 bits), v = scale (f32 bits)

struct P {
    a: vec4<u32>,
    b: vec4<u32>,
}

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read>       shp: array<i32>;
@group(0) @binding(3) var<uniform>             p: P;

const Y_STRIDE: u32 = 65535u * 256u;

// PCG hash (Jarzynski & Olano, "Hash Functions for GPU Rendering").
fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= p.a.y) { return; }
    switch p.a.x {
        case 0u: {
            let rank = p.a.z;
            var rem = idx;
            var src = 0u;
            var stride = 1u;
            for (var k: u32 = 0u; k < rank; k = k + 1u) {
                let ax = rank - 1u - k;
                let d = u32(shp[ax]);
                var c = rem % d;
                rem = rem / d;
                if (shp[rank + ax] != 0) { c = d - 1u - c; }
                src = src + c * stride;
                stride = stride * d;
            }
            out[idx] = input[src];
        }
        case 1u: {
            let size = p.a.z;
            let inner = p.a.w;
            let d = (idx / inner) % size;
            let sd = (d + size - p.b.x) % size;
            out[idx] = input[idx + (sd - d) * inner];
        }
        case 2u, 3u: {
            let cols = p.a.w;
            let j = i32(idx % cols);
            let i = i32((idx / cols) % p.a.z);
            let k = bitcast<i32>(p.b.x);
            var zero = j > i + k;
            if (p.a.x == 3u) { zero = j < i + k; }
            out[idx] = select(input[idx], 0.0, zero);
        }
        case 4u: {
            let h = pcg(idx ^ pcg(p.b.x ^ pcg(p.b.y)));
            let r = f32(h >> 8u) * (1.0 / 16777216.0);
            out[idx] = select(input[idx] * bitcast<f32>(p.b.w), 0.0, r < bitcast<f32>(p.b.z));
        }
        default: {}
    }
}

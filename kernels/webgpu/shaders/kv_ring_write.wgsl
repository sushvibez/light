// KV ring write: ring[b, h, (slot0 + t) % Cap, d] = src[off + b*sb + h*sh + t*st + d],
// one thread per source element.
// params[0]: [B*H*T*D, H, T, D]; params[1]: [Cap, slot0, sb, sh]; params[2]: [st, off, 0, 0]

@group(0) @binding(0) var<storage, read>       src: array<f32>;
@group(0) @binding(1) var<storage, read_write> ring: array<f32>;
@group(0) @binding(2) var<uniform>             params: array<vec4<u32>, 3>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    let p0 = params[0];
    let p1 = params[1];
    let p2 = params[2];
    if (idx >= p0.x) { return; }
    let H = p0.y;
    let T = p0.z;
    let D = p0.w;
    let d = idx % D;
    let t = (idx / D) % T;
    let h = (idx / D / T) % H;
    let b = idx / D / T / H;
    let slot = (p1.y + t) % p1.x;
    ring[((b * H + h) * p1.x + slot) * D + d] = src[p2.y + b * p1.z + h * p1.w + t * p2.x + d];
}

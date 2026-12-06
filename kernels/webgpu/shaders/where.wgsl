// where(cond, a, b) with broadcasting: cond is U8 (bytes packed in u32
// words), a / b / out have 1 (4-byte dtypes) or 2 (8-byte) words per element.
// shp: [dims[rank], cStrides[rank], aStrides[rank], bStrides[rank]] (i32)
// params:  [n, rank, width (words per element), 0]
// params2: [cOffset, aOffset, bOffset, 0] (element offsets)

@group(0) @binding(0) var<storage, read>       c: array<u32>;
@group(0) @binding(1) var<storage, read>       a: array<u32>;
@group(0) @binding(2) var<storage, read>       b: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
@group(0) @binding(4) var<storage, read>       shp: array<i32>;
@group(0) @binding(5) var<uniform>             params: vec4<u32>;
@group(0) @binding(6) var<uniform>             params2: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= params.x) { return; }
    let rank = params.y;
    let width = params.z;
    var rem = i32(idx);
    var cOff = i32(params2.x);
    var aOff = i32(params2.y);
    var bOff = i32(params2.z);
    for (var j: u32 = 0u; j < rank; j = j + 1u) {
        let ax = rank - 1u - j;
        let d = shp[ax];
        let k = rem % d;
        rem = rem / d;
        cOff = cOff + k * shp[rank + ax];
        aOff = aOff + k * shp[2u * rank + ax];
        bOff = bOff + k * shp[3u * rank + ax];
    }
    let co = u32(cOff);
    let pick = ((c[co >> 2u] >> ((co & 3u) * 8u)) & 255u) != 0u;
    for (var w: u32 = 0u; w < width; w = w + 1u) {
        if (pick) {
            out[width * idx + w] = a[width * u32(aOff) + w];
        } else {
            out[width * idx + w] = b[width * u32(bOff) + w];
        }
    }
}

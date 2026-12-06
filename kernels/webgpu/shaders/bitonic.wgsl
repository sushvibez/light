// Bitonic sort of every row of P (a power of two) keys, padded rows, with
// the original column carried along. Keys are order-preserving (hi, lo) u32
// pairs: f32 (bits with the sign flipped, all bits for negatives; -0 as
// +0), i32 (sign flipped), i64 (high word sign flipped, low word). Phases
// (params[0].w):
//   0 init:  keys and positions of row r from src (pad: position 0xffffffff)
//   1 step:  one (k, j) compare-exchange stage of the network
//   2 out:   vals[r*outCols+c] = src[r*cols+pos] (ew words each), I64 positions
// The order is total: pads last, then by value (descending when desc),
// ties by original column, so the result equals a stable sort's.
// params[0]: [total (rows * P, or rows * outCols for phase 2), P, cols, phase]
// params[1]: [j, k, outCols, desc]
// params[2]: [mode (0 f32, 1 i32, 2 i64), ew (words per element), 0, 0]

@group(0) @binding(0) var<storage, read>       src: array<u32>;
@group(0) @binding(1) var<storage, read_write> key: array<u32>;
@group(0) @binding(2) var<storage, read_write> pos: array<u32>;
@group(0) @binding(3) var<storage, read_write> vals: array<u32>;
@group(0) @binding(4) var<storage, read_write> outIdx: array<u32>;
@group(0) @binding(5) var<uniform>             params: array<vec4<u32>, 3>;

const Y_STRIDE: u32 = 65535u * 256u;
const PAD: u32 = 0xffffffffu;

// less reports (ha, la) < (hb, lb).
fn less(ha: u32, la: u32, hb: u32, lb: u32) -> bool {
    return (ha < hb) || ((ha == hb) && (la < lb));
}

// before reports whether element a comes before element b in the final order.
fn before(ha: u32, la: u32, ia: u32, hb: u32, lb: u32, ib: u32, desc: bool) -> bool {
    if ((ia == PAD) || (ib == PAD)) { return (ib == PAD) && (ia != PAD); }
    if ((ha != hb) || (la != lb)) {
        if (desc) { return less(hb, lb, ha, la); }
        return less(ha, la, hb, lb);
    }
    return ia < ib;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x + gid.y * Y_STRIDE;
    let total = params[0].x;
    if (t >= total) { return; }
    let P = params[0].y;
    let cols = params[0].z;
    let phase = params[0].w;
    let desc = params[1].w == 1u;
    let mode = params[2].x;
    let ew = params[2].y;
    if (phase == 0u) {
        let r = t / P;
        let c = t % P;
        var hi = 0u;
        var lo = 0u;
        var p = PAD;
        if (c < cols) {
            let s = (r * cols + c) * ew;
            p = c;
            if (mode == 0u) {
                var b = src[s];
                if (b == 0x80000000u) { b = 0u; }
                hi = select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
            } else if (mode == 1u) {
                hi = src[s] ^ 0x80000000u;
            } else {
                lo = src[s];
                hi = src[s + 1u] ^ 0x80000000u;
            }
        }
        key[2u * t] = hi;
        key[2u * t + 1u] = lo;
        pos[t] = p;
        return;
    }
    if (phase == 1u) {
        let j = params[1].x;
        let k = params[1].y;
        let c = t % P;
        let pc = c ^ j;
        if (pc <= c) { return; }
        let a = t;
        let b = t - c + pc;
        let ha = key[2u * a];
        let la = key[2u * a + 1u];
        let hb = key[2u * b];
        let lb = key[2u * b + 1u];
        let ia = pos[a];
        let ib = pos[b];
        var swap = false;
        if ((c & k) == 0u) {
            swap = before(hb, lb, ib, ha, la, ia, desc);
        } else {
            swap = before(ha, la, ia, hb, lb, ib, desc);
        }
        if (swap) {
            key[2u * a] = hb;
            key[2u * a + 1u] = lb;
            key[2u * b] = ha;
            key[2u * b + 1u] = la;
            pos[a] = ib;
            pos[b] = ia;
        }
        return;
    }
    let outCols = params[1].z;
    let r = t / outCols;
    let c = t % outCols;
    let p = pos[r * P + c];
    let s = (r * cols + p) * ew;
    for (var w = 0u; w < ew; w = w + 1u) {
        vals[t * ew + w] = src[s + w];
    }
    outIdx[2u * t] = p;
    outIdx[2u * t + 1u] = 0u;
}

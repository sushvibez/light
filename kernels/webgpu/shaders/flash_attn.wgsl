// Attention for one query row per workgroup with an online softmax over
// tiles of 64 keys (the score matrix is never materialised): ops.FlashAttention
// (q, k, v (BH, S, D), optional causal mask) and ops.AttnDecode (one query
// per (b, h) against the first n slots of a (B, H, Cap, D) ring).
//
// params[0]: [D, S, kvRows, nKeys]
// params[1]: [causal, H, qb, qh]
// params[2]: [qi, qoff, scale bits, rows]
// Row r = bh * S + i; q[r] at qoff + (bh / H) * qb + (bh % H) * qh + i * qi;
// keys / values of bh at bh * kvRows * D; keys 0 .. (causal ? i + 1 : nKeys);
// out[r * D + d]. Each of the 64 threads owns dims lid, lid + 64, ... (D <= 512).
// Dispatch: one workgroup per row (Rows grid).

const T: u32 = 64u;
const MAXD: u32 = 512u;
const NEG: f32 = -3.0e38;

@group(0) @binding(0) var<storage, read>       q: array<f32>;
@group(0) @binding(1) var<storage, read>       k: array<f32>;
@group(0) @binding(2) var<storage, read>       v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform>             params: array<vec4<u32>, 4>;

var<workgroup> qs: array<f32, 512>;
var<workgroup> sc: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let lid = lid3.x;
    let D = params[0].x;
    let S = params[0].y;
    let kvRows = params[0].z;
    let nKeys = params[0].w;
    let causal = params[1].x == 1u;
    let H = params[1].y;
    let qb = params[1].z;
    let qh = params[1].w;
    let qi = params[2].x;
    let qoff = params[2].y;
    let scale = bitcast<f32>(params[2].z);
    let rows = params[2].w;

    let row = params[3].x + wid.x + wid.y * 65535u;
    if (row >= rows) { return; } // uniform per workgroup
    let bh = row / S;
    let i = row % S;
    let qBase = qoff + (bh / H) * qb + (bh % H) * qh + i * qi;
    for (var d = lid; d < D; d = d + T) {
        qs[d] = q[qBase + d];
    }
    workgroupBarrier();

    let kvBase = bh * kvRows * D;
    var jMax = nKeys;
    if (causal) { jMax = min(i + 1u, nKeys); }

    var acc: array<f32, 8>;
    for (var c = 0u; c < 8u; c = c + 1u) { acc[c] = 0.0; }
    var m: f32 = NEG;
    var l: f32 = 0.0;

    for (var j0 = 0u; j0 < jMax; j0 = j0 + T) {
        let j = j0 + lid;
        var s: f32 = NEG;
        if (j < jMax) {
            let kb = kvBase + j * D;
            var dot: f32 = 0.0;
            for (var d = 0u; d < D; d = d + 1u) {
                dot = dot + qs[d] * k[kb + d];
            }
            s = dot * scale;
        }
        sc[lid] = s;
        workgroupBarrier();
        let nt = min(T, jMax - j0);
        var mt: f32 = NEG;
        for (var t = 0u; t < nt; t = t + 1u) { mt = max(mt, sc[t]); }
        let mNew = max(m, mt);
        let corr = exp(m - mNew);
        workgroupBarrier(); // every thread has read the scores
        sc[lid] = select(0.0, exp(s - mNew), lid < nt);
        workgroupBarrier();
        var lt: f32 = 0.0;
        for (var t = 0u; t < nt; t = t + 1u) { lt = lt + sc[t]; }
        l = l * corr + lt;
        var c = 0u;
        for (var d = lid; d < D; d = d + T) {
            var a = acc[c] * corr;
            for (var t = 0u; t < nt; t = t + 1u) {
                a = a + sc[t] * v[kvBase + (j0 + t) * D + d];
            }
            acc[c] = a;
            c = c + 1u;
        }
        m = mNew;
        workgroupBarrier();
    }
    var inv: f32 = 0.0;
    if (l > 0.0) { inv = 1.0 / l; }
    var c = 0u;
    for (var d = lid; d < D; d = d + T) {
        out[row * D + d] = acc[c] * inv;
        c = c + 1u;
    }
}

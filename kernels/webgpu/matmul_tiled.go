//go:build !nowebgpu

package webgpu

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/sushvibez/light/internal/wgpudev"
)

// Register-tiled matrix multiply: C (M, N) = A (M, K) · B, with B row-major
// (K, N) (transB 0), the row-major (N, K) weight read transposed (transB 1,
// nn.Linear), or a 16-bit (bf16 / f16) (N, K) weight stored two to a word.
//
// A workgroup of WX x WY threads computes a BM x BN tile (BM = WY*TM,
// BN = WX*TN). K is walked in steps of TK: the workgroup stages A's
// BM x TK block as vec4s along k ([m][k/4]) and B's TK x BN block as vec4s
// along n ([k][n/4]) in workgroup memory, transposing (N, K) weights 4x4 in
// registers on the way in. Each thread then keeps TM x TN accumulators
// (TM rows, TN/4 vec4s over columns) and per k does TM broadcasts of an A
// element times TN/4 vec4s of B with fma: TM + TN/4 workgroup loads per
// TM*TN/4 vec4 fmas, against one load per fma in the 16x16 kernel. A
// thread's columns are WX*4 apart (tx + j*WX), so neighbouring threads read
// neighbouring vec4s of B and store neighbouring vec4s of C.
//
// With K and N multiples of 4 (aligned), A, B and C are read and written as
// vec4s (16-bit weights as word pairs); otherwise one element at a time,
// zero-filled at the edges, so any M, N, K works.
//
// FXC (wgpu's D3D12 shader compiler) miscompiled `(...) / 4u` on values
// built from loop indices (see conv_tiled.go): the generated code shifts
// instead, and every vector component is named, never indexed.
type mmCfg struct {
	TM, TN int    // per thread: rows, columns (TN a multiple of 4)
	WX, WY int    // threads along N, along M
	TK     int    // k per step (a multiple of 4)
	B      string // "n" (B is (K, N)), "t" ((N, K) f32), "bf16" or "f16" ((N, K) 16-bit, the format fixed in the shader)
	V4     bool   // K % 4 == 0 and N % 4 == 0: vec4 loads and stores
	G      int    // tiles visited G rows of tiles at a time (L3 reuse); 0 row by row
	AG     bool   // A read straight from global memory (threads of a row share the loads), not staged
	PF     bool   // the next k step's tile is fetched into registers during this one's arithmetic
}

func (c mmCfg) bm() int   { return c.WY * c.TM }
func (c mmCfg) bn() int   { return c.WX * c.TN }
func (c mmCfg) wg() int   { return c.WX * c.WY }
func (c mmCfg) w16() bool { return c.B == "bf16" || c.B == "f16" }

// sharedFloats is the workgroup memory the tile needs, in floats.
func (c mmCfg) sharedFloats() int {
	if c.AG {
		return c.TK * c.bn()
	}
	return c.bm()*c.TK + c.TK*c.bn()
}

func (c mmCfg) fits() bool {
	return c.TM >= 1 && c.TN >= 4 && c.TN%4 == 0 && c.TK >= 4 && c.TK%4 == 0 &&
		c.wg() >= 1 && c.wg() <= 256 && c.sharedFloats() <= tileSharedFloats
}

func (c mmCfg) name() string {
	v := ""
	if c.V4 {
		v = "_v4"
	}
	if c.AG {
		v += "_ag"
	}
	if c.PF {
		v += "_pf"
	}
	return fmt.Sprintf("matmul_tiled_%s_m%dn%d_w%dx%d_k%d_g%d%s", c.B, c.TM, c.TN, c.WX, c.WY, c.TK, c.G, v)
}

// mmDefault is the tile used unless LIGHT_MM_TILE overrides it.
var mmDefault = mmCfg{TM: 4, TN: 8, WX: 16, WY: 16, TK: 16}

// mmTile returns the configuration for a B layout: mmDefault, or
// LIGHT_MM_TILE=TM,TN,WX,WY,TK (tuning only).
func mmTile(b string, v4 bool) mmCfg {
	c := mmDefault
	if s := os.Getenv("LIGHT_MM_TILE"); s != "" {
		if f := strings.Split(s, ","); len(f) == 5 {
			v := make([]int, 5)
			ok := true
			for i := range f {
				n, err := strconv.Atoi(strings.TrimSpace(f[i]))
				ok = ok && err == nil
				v[i] = n
			}
			if ok {
				c = mmCfg{TM: v[0], TN: v[1], WX: v[2], WY: v[3], TK: v[4], G: c.G}
			}
		}
	}
	if g, err := strconv.Atoi(os.Getenv("LIGHT_MM_GROUP")); err == nil && g >= 0 {
		c.G = g
	}
	if s := os.Getenv("LIGHT_MM_AG"); s != "" {
		c.AG = s == "1"
	}
	if s := os.Getenv("LIGHT_MM_PF"); s != "" {
		c.PF = s == "1"
	}
	c.B, c.V4 = b, v4
	return c
}

// matmulOld reports whether LIGHT_WEBGPU_MATMUL=old selects the 16x16
// kernels (matmul.wgsl, matmul16.wgsl), kept for comparison.
func matmulOld() bool { return os.Getenv("LIGHT_WEBGPU_MATMUL") == "old" }

var (
	mmSrcMu sync.Mutex
	mmSrc   = map[mmCfg]string{}
)

func (c mmCfg) source() string {
	mmSrcMu.Lock()
	defer mmSrcMu.Unlock()
	if s, ok := mmSrc[c]; ok {
		return s
	}
	s := c.generate()
	mmSrc[c] = s
	// Every output element lies in one tile and is written once, unread.
	wgpudev.MarkFullWrite(uint32(c.bm()*c.bn()), c.name())
	return s
}

// runTiledMatmul dispatches C = A · B for the B layout of c. params are
// [M, N, K, mode] (mode unused: a 16-bit format is fixed per shader).
func runTiledMatmul(d *wgpudev.Device, c mmCfg, binds []wgpudev.Binding, M, N int) error {
	if !c.fits() {
		return fmt.Errorf("webgpu matmul: tile %s does not fit", c.name())
	}
	return d.Run(c.name(), c.source(), binds, uint32((M+c.bm()-1)/c.bm()), uint32((N+c.bn()-1)/c.bn()), 1)
}

func (c mmCfg) generate() string {
	var b strings.Builder
	w := func(format string, a ...any) { fmt.Fprintf(&b, format, a...) }
	at, bt, ot := "f32", "f32", "f32"
	if c.V4 {
		at, bt, ot = "vec4<f32>", "vec4<f32>", "vec4<f32>"
	}
	if c.w16() {
		bt = "u32"
		if c.V4 {
			bt = "vec2<u32>"
		}
	}
	tnv := c.TN / 4
	sA := ""
	if !c.AG {
		sA = fmt.Sprintf("var<workgroup> sA: array<vec4<f32>, %d>; // [m][k/4]\n", c.bm()*c.TK/4)
	}
	w(`// Generated by kernels/webgpu/matmul_tiled.go (%s).
// C (M, N) = A (M, K) . B; params = M, N, K, unused.
@group(0) @binding(0) var<storage, read>       a: array<%s>;
@group(0) @binding(1) var<storage, read>       b: array<%s>;
@group(0) @binding(2) var<storage, read_write> result: array<%s>;
@group(0) @binding(3) var<uniform>             params: vec4<u32>;

const TM: u32 = %du;
const WX: u32 = %du;
const WY: u32 = %du;
const TK: u32 = %du;
const BM: u32 = %du;
const BN: u32 = %du;
const TKV: u32 = %du;
const BNV: u32 = %du;
const WG: u32 = %du;

%svar<workgroup> sB: array<vec4<f32>, %d>; // [k][n/4]
`, c.name(), at, bt, ot, c.TM, c.WX, c.WY, c.TK, c.bm(), c.bn(), c.TK/4, c.bn()/4, c.wg(),
		sA, c.TK*c.bn()/4)

	// Scalar loaders for the unaligned variants.
	if c.w16() {
		w("\nconst F16: bool = %v;\n", c.B == "f16")
	}
	if !c.V4 {
		w(`
fn ldA(row: u32, k: u32, M: u32, K: u32) -> f32 {
    if (row < M && k < K) { return a[row * K + k]; }
    return 0.0;
}
`)
		switch c.B {
		case "n":
			w(`
fn ldB(k: u32, n: u32, N: u32, K: u32) -> f32 {
    if (k < K && n < N) { return b[k * N + n]; }
    return 0.0;
}
`)
		case "t":
			w(`
fn ldB(n: u32, k: u32, N: u32, K: u32) -> f32 {
    if (k < K && n < N) { return b[n * K + k]; }
    return 0.0;
}
`)
		case "bf16", "f16":
			w(`
fn ldB(n: u32, k: u32, N: u32, K: u32) -> f32 {
    if (k >= K || n >= N) { return 0.0; }
    let i = n * K + k;
    let word = b[i >> 1u];
    let hi = (i & 1u) == 1u;
    if (F16) {
        let v = unpack2x16float(word);
        return select(v.x, v.y, hi);
    }
    return bitcast<f32>(select(word << 16u, word & 0xffff0000u, hi));
}
`)
		}
	} else if c.w16() {
		w(`
fn ldB4(n: u32, k: u32, N: u32, K: u32) -> vec4<f32> {
    if (n >= N || k >= K) { return vec4<f32>(0.0); }
    let p = b[(n * K + k) >> 2u];
    if (F16) {
        return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
    }
    return vec4<f32>(bitcast<f32>(p.x << 16u), bitcast<f32>(p.x & 0xffff0000u),
                     bitcast<f32>(p.y << 16u), bitcast<f32>(p.y & 0xffff0000u));
}
`)
	} else if c.B == "t" {
		w(`
fn ldB4(n: u32, k: u32, N: u32, K: u32) -> vec4<f32> {
    if (n >= N || k >= K) { return vec4<f32>(0.0); }
    return b[(n * K + k) >> 2u];
}
`)
	}

	w(`
@compute @workgroup_size(%d)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let M = params.x;
    let N = params.y;
    let K = params.z;
    let tx = lid %% WX;
    let ty = lid / WX;
`, c.wg())
	if c.G > 0 {
		// Tile id t walks G rows of tiles column by column, so the tiles in
		// flight share A rows and B columns in the cache.
		w(`    let tilesM = nwg.x;
    let t = wid.x + wid.y * tilesM;
    let span = %du * nwg.y;
    let first = (t / span) * %du;
    let gsz = min(tilesM - first, %du);
    let r = t %% span;
    let m0 = (first + r %% gsz) * BM;
    let n0 = (r / gsz) * BN;
`, c.G, c.G, c.G)
	} else {
		w(`    _ = nwg;
    let m0 = wid.x * BM;
    let n0 = wid.y * BN;
`)
	}
	for i := 0; i < c.TM; i++ {
		for j := 0; j < tnv; j++ {
			w("    var c%d_%d = vec4<f32>(0.0);\n", i, j)
		}
	}
	// ldA4 is a vec4 of A along k at (row, k), zero outside.
	ldA4 := func(row, k string) string {
		if c.V4 {
			return fmt.Sprintf("select(vec4<f32>(0.0), a[(min(%s, M - 1u) * K + min(%s, K - 4u)) >> 2u], %s < M && %s < K)", row, k, row, k)
		}
		return fmt.Sprintf("vec4<f32>(ldA(%[1]s, %[2]s, M, K), ldA(%[1]s, %[2]s + 1u, M, K), ldA(%[1]s, %[2]s + 2u, M, K), ldA(%[1]s, %[2]s + 3u, M, K))", row, k)
	}
	// The tile loads, unrolled: thread lid moves elements lid + u*WG of
	// the tile. fetch reads them from global memory into registers (for
	// the k step starting at kExpr), put stores the registers in
	// workgroup memory; with PF the next step's fetch overlaps this
	// step's arithmetic.
	nA := (c.bm()*c.TK/4 + c.wg() - 1) / c.wg()
	nBn := (c.TK*c.bn()/4 + c.wg() - 1) / c.wg()
	nBt := (c.TK/4*c.bn()/4 + c.wg() - 1) / c.wg()
	guard := func(u, total int) string {
		if (u+1)*c.wg() <= total {
			return "true"
		}
		return fmt.Sprintf("lid + %du < %du", u*c.wg(), total)
	}
	fetch := func(kExpr string) {
		w("        {\n            let kt = %s;\n", kExpr)
		if !c.AG {
			for u := range nA {
				w("            { let i = lid + %du; pa%d = %s; }\n", u*c.wg(), u, ldA4("(m0 + i / TKV)", "(kt + (i % TKV) * 4u)"))
			}
		}
		switch c.B {
		case "n":
			for u := range nBn {
				w("            { let i = lid + %du; let k = kt + i / BNV; let n = n0 + (i %% BNV) * 4u;\n", u*c.wg())
				if c.V4 {
					w("              pb%d_0 = select(vec4<f32>(0.0), b[(min(k, K - 1u) * N + min(n, N - 4u)) >> 2u], k < K && n < N); }\n", u)
				} else {
					w("              pb%d_0 = vec4<f32>(ldB(k, n, N, K), ldB(k, n + 1u, N, K), ldB(k, n + 2u, N, K), ldB(k, n + 3u, N, K)); }\n", u)
				}
			}
		default:
			for u := range nBt {
				w("            { let i = lid + %du; let n = n0 + (i / TKV) * 4u; let k = kt + (i %% TKV) * 4u;\n", u*c.wg())
				for t := 0; t < 4; t++ {
					if c.V4 {
						w("              pb%d_%d = ldB4(n + %du, k, N, K);\n", u, t, t)
					} else {
						w("              pb%d_%d = vec4<f32>(ldB(n + %[3]du, k, N, K), ldB(n + %[3]du, k + 1u, N, K), ldB(n + %[3]du, k + 2u, N, K), ldB(n + %[3]du, k + 3u, N, K));\n", u, t, t)
					}
				}
				w("            }\n")
			}
		}
		w("        }\n")
	}
	put := func() {
		if !c.AG {
			for u := range nA {
				w("        if (%s) { sA[lid + %du] = pa%d; }\n", guard(u, c.bm()*c.TK/4), u*c.wg(), u)
			}
		}
		switch c.B {
		case "n":
			for u := range nBn {
				w("        if (%s) { sB[lid + %du] = pb%d_0; }\n", guard(u, c.TK*c.bn()/4), u*c.wg(), u)
			}
		default:
			for u := range nBt {
				w("        if (%s) {\n            let i = lid + %du;\n            let kq = i %% TKV;\n            let nq = i / TKV;\n", guard(u, c.TK/4*c.bn()/4), u*c.wg())
				for s, comp := range []string{"x", "y", "z", "w"} {
					w("            sB[(kq * 4u + %du) * BNV + nq] = vec4<f32>(pb%[2]d_0.%[3]s, pb%[2]d_1.%[3]s, pb%[2]d_2.%[3]s, pb%[2]d_3.%[3]s);\n", s, u, comp)
				}
				w("        }\n")
			}
		}
	}
	if !c.AG {
		for u := range nA {
			w("    var pa%d = vec4<f32>(0.0);\n", u)
		}
	}
	nB, nT := nBt, 4
	if c.B == "n" {
		nB, nT = nBn, 1
	}
	for u := range nB {
		for t := range nT {
			w("    var pb%d_%d = vec4<f32>(0.0);\n", u, t)
		}
	}
	if c.PF {
		fetch("0u")
	}
	w("    for (var k0 = 0u; k0 < K; k0 += TK) {\n")
	if !c.PF {
		fetch("k0")
	}
	put()
	w("        workgroupBarrier();\n")
	if c.PF {
		w("        if (k0 + TK < K) {\n")
		fetch("k0 + TK")
		w("        }\n")
	}
	w("        for (var kq = 0u; kq < TKV; kq++) {\n")
	for i := 0; i < c.TM; i++ {
		if c.AG {
			w("            let a%d = %s;\n", i, ldA4(fmt.Sprintf("(m0 + ty * TM + %du)", i), "(k0 + kq * 4u)"))
		} else {
			w("            let a%d = sA[(ty * TM + %du) * TKV + kq];\n", i, i)
		}
	}
	for s, comp := range []string{"x", "y", "z", "w"} {
		for j := 0; j < tnv; j++ {
			w("            let b%d_%d = sB[(kq * 4u + %du) * BNV + tx + %du * WX];\n", s, j, s, j)
		}
		for i := 0; i < c.TM; i++ {
			for j := 0; j < tnv; j++ {
				w("            c%d_%d = fma(vec4<f32>(a%d.%s), b%d_%d, c%d_%d);\n", i, j, i, comp, s, j, i, j)
			}
		}
	}
	w(`        }
        workgroupBarrier();
    }
`)
	for i := 0; i < c.TM; i++ {
		w("    let row%d = m0 + ty * TM + %du;\n", i, i)
		w("    if (row%d < M) {\n", i)
		for j := 0; j < tnv; j++ {
			w("        let col%d_%d = n0 + (tx + %du * WX) * 4u;\n", i, j, j)
			if c.V4 {
				w("        if (col%d_%d < N) { result[(row%d * N + col%d_%d) >> 2u] = c%d_%d; }\n", i, j, i, i, j, i, j)
			} else {
				for s, comp := range []string{"x", "y", "z", "w"} {
					w("        if (col%d_%d + %du < N) { result[row%d * N + col%d_%d + %du] = c%d_%d.%s; }\n", i, j, s, i, i, j, s, i, j, comp)
				}
			}
		}
		w("    }\n")
	}
	w("}\n")
	return b.String()
}

package cpu

import (
	"math"
	"unsafe"
)

// arm64's Go compiler fuses x·y + z (and x·y − z, z − x·y) into one FMADD /
// FNMSUB / FMSUB wherever a float64 product feeds a sum, so the scalar scan
// (mambaScan, decayExp) rounds differently there than on amd64. These are
// its arm64 forms with the fusions spelled out as math.FMA (read from the
// compiled code; TestNEONDecayExpFusedForm checks decayExpFused against
// decayExp bit for bit on arm64). mambaStep4NEON computes exactly these.

// decayExpFused is decayExp's polynomial path as arm64 compiles it:
// k = int64(fma(x, log2e8, −0.5)); r = (x − fk·ln2hi8) − fk·ln2lo8, each
// step fused; p = (1 + r) + r2·((0.5 + r/6) + r2·(1/24 + r/120)), every
// product-sum fused; then p·2^((k&7)/8)·2^(k>>3) rounded as before.
func decayExpFused(x float64) float64 {
	k := int64(math.FMA(x, log2e8, -0.5))
	fk := float64(k)
	r := math.FMA(-fk, ln2lo8, math.FMA(-fk, ln2hi8, x))
	r2 := r * r
	p := math.FMA(r2, math.FMA(r2, math.FMA(r, 1.0/120, 1.0/24), math.FMA(r, 1.0/6, 0.5)), 1+r)
	return p * exp2Eighths[k&7] * math.Float64frombits(uint64((k>>3)+1023)<<52)
}

// mambaNEONConst: mambaStep4NEON's 2-lane rows (mamba_arm64.s loads them
// in this order): log2e8, −0.5, ln2hi8, ln2lo8, 0.5, 1/6, 1/24, 1/120, 1;
// int64 7 and 1023; the TBL index copying each lane's low byte to all its
// bytes, the byte offsets 0..7 of each lane; then exp2Eighths.
var mambaNEONConst = func() (c [34]float64) {
	for i, v := range []float64{log2e8, -0.5, ln2hi8, ln2lo8, 0.5, 1.0 / 6, 1.0 / 24, 1.0 / 120, 1} {
		c[2*i], c[2*i+1] = v, v
	}
	for i, u := range []uint64{7, 7, 1023, 1023, 0, 0x0808080808080808, 0x0706050403020100, 0x0706050403020100} {
		c[18+i] = math.Float64frombits(u)
	}
	copy(c[26:], exp2Eighths[:])
	return c
}()

// mambaStep4Fused is one time step of four channels (mambaStep4AVX2's
// arguments) in the arm64 scalar scan's arithmetic: h = fma(u, B,
// decayExpFused(a·dt)·h), y = fma(h, C, y) from +0, states in order.
// Every decay must be in decayExp's polynomial range (a·dt in [−700, 0]).
func mambaStep4Fused(h, a *float64, bc *float32, n int, cn int, dtu, y *float64) {
	hs, as := unsafe.Slice(h, 4*n), unsafe.Slice(a, 4*n)
	b, d, ys := unsafe.Slice(bc, cn+n), unsafe.Slice(dtu, 8), unsafe.Slice(y, 4)
	for l := range 4 {
		s := 0.0
		for i := range n {
			j := 4*i + l
			hs[j] = math.FMA(d[4+l], float64(b[i]), decayExpFused(as[j]*d[l])*hs[j])
			s = math.FMA(hs[j], float64(b[cn+i]), s)
		}
		ys[l] = s
	}
}

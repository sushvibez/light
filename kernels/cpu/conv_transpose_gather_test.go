package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

// convTranspose1dOverlapAdd is the F32 path before the gather: the GEMM's
// columns overlap-added channel by channel, iw ascending.
func convTranspose1dOverlapAdd(inS, wS, biasS, outS []float32, N, Cin, W, CoutG, kW, Wout, s, p, groups int) {
	CinG := Cin / groups
	Cout := CoutG * groups
	ncol := CoutG * kW
	xt := make([]float32, W*CinG)
	cols := make([]float32, W*ncol)
	for n := range N {
		for g := range groups {
			for cig := range CinG {
				for iw, v := range inS[(n*Cin+g*CinG+cig)*W:][:W] {
					xt[iw*CinG+cig] = v
				}
			}
			if !matmulF32Fast(xt, 0, []int{CinG, 1}, wS[g*CinG*ncol:][:CinG*ncol], 0, []int{ncol, 1}, cols, W, CinG, ncol) {
				panic("layout")
			}
			for cog := range CoutG {
				co := g*CoutG + cog
				o := outS[(n*Cout+co)*Wout:][:Wout]
				for i := range o {
					o[i] = 0
					if biasS != nil {
						o[i] = biasS[co]
					}
				}
				for iw := range W {
					for kx, v := range cols[iw*ncol+cog*kW:][:kW] {
						if ow := iw*s - p + kx; ow >= 0 && ow < Wout {
							o[ow] += v
						}
					}
				}
			}
		}
	}
}

// The gather gives the overlap-add's bits (grouped, padded, with and
// without bias, and cropped outputs: every prefix is the same); the
// depthwise path, whose products no longer go through the GEMM, is within
// float32 rounding of a float64 sum.
func TestConvTranspose1dGatherMatchesOverlapAdd(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	rnd := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	for _, c := range []struct{ N, Cin, W, CoutG, k, s, p, groups, crop int }{
		{1, 64, 37, 32, 16, 8, 0, 1, 8}, {2, 48, 50, 24, 10, 5, 0, 1, 5}, {1, 40, 29, 20, 7, 3, 2, 1, 0},
		{1, 32, 33, 8, 4, 2, 1, 4, 0}, {1, 24, 100, 16, 3, 4, 0, 2, 0}, {1, 512, 50, 1, 4, 2, 0, 512, 2},
		{2, 6, 41, 1, 5, 3, 1, 6, 1},
	} {
		x, w, b := rnd(c.N*c.Cin*c.W), rnd(c.Cin*c.CoutG*c.k), rnd(c.CoutG*c.groups)
		full := (c.W-1)*c.s - 2*c.p + c.k
		Wout := full - c.crop
		Cout := c.CoutG * c.groups
		for _, bias := range [][]float32{nil, b} {
			want := make([]float32, c.N*Cout*full)
			convTranspose1dOverlapAdd(x, w, bias, want, c.N, c.Cin, c.W, c.CoutG, c.k, full, c.s, c.p, c.groups)
			got := make([]float32, c.N*Cout*Wout)
			convTranspose1dF32(x, w, bias, got, c.N, c.Cin, c.W, c.CoutG, c.k, Wout, c.s, c.p, 1, c.groups)
			depthwise := c.Cin == c.groups && c.CoutG == 1
			worst := 0.0
			for nc := range c.N * Cout {
				for ow := range Wout {
					g, r := float64(got[nc*Wout+ow]), float64(want[nc*full+ow])
					if !depthwise && g != r {
						t.Fatalf("%+v bias %v: out[%d, %d] = %v, overlap-add %v", c, bias != nil, nc, ow, g, r)
					}
					worst = max(worst, math.Abs(g-r))
				}
			}
			if depthwise && worst > 1e-6 {
				t.Errorf("%+v bias %v: depthwise max diff %.3g", c, bias != nil, worst)
			}
		}
	}
}

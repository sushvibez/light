package cpu

import (
	"math"

	"github.com/sushvibez/light/internal/parallel"
)

// mambaVec selects mambaScan4 (amd64 with AVX2; a variable so tests can
// compare it with the scalar scan).
var mambaVec = mambaStep4OK

// mambaConsts holds decayExp's constants as 4-lane float64 rows, then the
// int32 rows 7 and 1023 (mambaStep4AVX2's layout).
var mambaConsts = func() (c [36]float64) {
	for l := range 4 {
		for i, v := range []float64{log2e8, 0.5, ln2hi8, ln2lo8, 1, 1.0 / 6, 1.0 / 24, 1.0 / 120} {
			c[4*i+l] = v
		}
	}
	for l := range 4 {
		ints := (*[8]int32)(unsafePointer(&c[32]))
		ints[l], ints[4+l] = 7, 1023
	}
	return c
}()

// mambaScan4 is mambaScan four channels at a time, one per float64 lane of
// mambaStep4AVX2, with the scalar scan's operations in its order, so the
// result has its bits. A step whose decays leave decayExp's polynomial
// range (a·dt below -700, a NaN dt, or a positive a) runs the scalar loop.
func mambaScan4(xs, dts, bc, ps, coef, st, fin, out []float32, B, T, E, R, N int) {
	W := R + 2*N
	groups := B * E / 4
	parallel.For(groups, 1+parallel.Grain/(4*T*N+1), func(lo, hi int) {
		h := make([]float64, 4*N)
		a := make([]float64, 4*N)
		var dtu, y [8]float64
		for g := lo; g < hi; g++ {
			b, e0 := (4*g)/E, (4*g)%E
			amin, apos := 0.0, false
			for l := range 4 {
				c := coef[(e0+l)*(N+2):]
				for n := range N {
					h[4*n+l] = float64(st[(b*E+e0+l)*N+n])
					av := float64(c[n])
					a[4*n+l] = av
					amin = min(amin, av)
					apos = apos || !(av <= 0)
				}
			}
			for t := range T {
				bt := b*T + t
				row := bc[bt*W+R : bt*W+W]
				var xv [4]float64
				vec := !apos
				for l := range 4 {
					e := e0 + l
					c := coef[e*(N+2):]
					xv[l] = float64(xs[bt*E+e])
					dt := softplus(float64(dts[bt*E+e] + c[N]))
					dtu[l], dtu[4+l] = dt, dt*xv[l]
					if !(amin*dt >= -700) {
						vec = false
					}
				}
				if vec {
					mambaStep4AVX2(&h[0], &a[0], &row[0], N, N, &dtu[0], &y[0], &mambaConsts[0], &exp2Eighths[0])
				} else {
					for l := range 4 {
						dt, u := dtu[l], dtu[4+l]
						s := 0.0
						for n := range N {
							h[4*n+l] = decayExp(a[4*n+l]*dt)*h[4*n+l] + u*float64(row[n])
							s += h[4*n+l] * float64(row[N+n])
						}
						y[l] = s
					}
				}
				for l := range 4 {
					e := e0 + l
					dskip := coef[e*(N+2)+N+1]
					yv := y[l] + float64(dskip)*xv[l]
					z := float64(ps[bt*2*E+E+e])
					out[bt*E+e] = float32(yv * z / (1 + math.Exp(-z)))
				}
			}
			for l := range 4 {
				for n := range N {
					fin[(b*E+e0+l)*N+n] = float32(h[4*n+l])
				}
			}
		}
	})
}

//go:build arm64 && !purego

package simd

import (
	"math/rand/v2"
	"testing"
	"time"
)

// Rough NEON vs pure-Go timings, logged (go test -v); no timing gates.
func TestNEONSpeedLog(t *testing.T) {
	timeIt := func(iters int, f func()) float64 {
		f()
		t0 := time.Now()
		for range iters {
			f()
		}
		return float64(time.Since(t0).Nanoseconds()) / float64(iters)
	}
	rng := rand.New(rand.NewPCG(19, 20))
	x, y := neonRand(rng, 4096), neonRand(rng, 4096)
	var sink float32
	dn := timeIt(20000, func() { sink += Dot(x, y) })
	dg := timeIt(20000, func() { sink += dotGo(x, y) })
	t.Logf("Dot n=4096: NEON %.0f ns/op, Go %.0f ns/op (%.1fx)", dn, dg, dg/dn)

	const m, n, k = 64, 96, 896
	a, w, out := neonRand(rng, m*k), neonRand(rng, n*k), make([]float32, m*n)
	mn := timeIt(20, func() { MatTB(a, k, w, k, out, n, m, n, k) })
	mg := timeIt(20, func() {
		for i := range m {
			for j := range n {
				out[i*n+j] = dotGo(a[i*k:i*k+k], w[j*k:j*k+k])
			}
		}
	})
	gf := func(ns float64) float64 { return 2 * m * n * k / ns }
	t.Logf("MatTB %dx%dx%d: NEON %.0f ns/op (%.1f GFLOP/s), Go %.0f ns/op (%.1f GFLOP/s) (%.1fx)", m, n, k, mn, gf(mn), mg, gf(mg), mg/mn)

	src, dst := neonRand(rng, 4096), make([]float32, 4096)
	pn := timeIt(2000, func() { TanhPolyTo(dst, src) })
	pg := timeIt(2000, func() {
		for i, v := range src {
			dst[i] = TanhPoly(v)
		}
	})
	t.Logf("TanhPolyTo n=4096: NEON %.0f ns/op, Go %.0f ns/op (%.1fx)", pn, pg, pg/pn)

	en := timeIt(2000, func() { sink += ExpSum(dst, src, 0.5) })
	eg := timeIt(2000, func() {
		for i, v := range src {
			dst[i] = float32(expRef(float64(v - 0.5)))
			sink += dst[i]
		}
	})
	t.Logf("ExpSum n=4096: NEON %.0f ns/op, float64 Go %.0f ns/op (%.1fx)", en, eg, eg/en)
	gn := timeIt(500, func() { GELUErf(dst, src) })
	gg := timeIt(500, func() {
		for i, v := range src {
			dst[i] = float32(geluErfRef(float64(v)))
		}
	})
	t.Logf("GELUErf n=4096: NEON %.0f ns/op, float64 Go %.0f ns/op (%.1fx)", gn, gg, gg/gn)
	_ = sink
}

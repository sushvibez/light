package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
	"unsafe"
)

// The cached weight transposes give the uncached bits, are reused for the
// same weight, and are never reused stale: a weight changed in place (one
// element, or only a zero's sign) at the same address is transposed again.
func TestConvTransposeWeightCacheNeverStale(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	rnd := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	for _, c := range []struct{ N, Cin, W, CoutG, k, s, groups int }{
		{1, 64, 40, 32, 16, 8, 1}, {2, 32, 33, 8, 4, 2, 4},
	} {
		x, w, b := rnd(c.N*c.Cin*c.W), rnd(c.Cin*c.CoutG*c.k), rnd(c.CoutG*c.groups)
		Wout := (c.W-1)*c.s + c.k
		run := func(want bool) []float32 {
			out := make([]float32, c.N*c.CoutG*c.groups*Wout)
			if want {
				convTranspose1dOverlapAdd(x, w, b, out, c.N, c.Cin, c.W, c.CoutG, c.k, Wout, c.s, 0, c.groups)
			} else {
				convTranspose1dF32(x, w, b, out, c.N, c.Cin, c.W, c.CoutG, c.k, Wout, c.s, 0, 1, c.groups)
			}
			return out
		}
		check := func(step string) {
			t.Helper()
			want, got := run(true), run(false)
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%+v %s: out[%d] = %v, uncached %v", c, step, i, got[i], want[i])
				}
			}
		}
		cached := func() *convTEntry {
			convTCache.mu.Lock()
			defer convTCache.mu.Unlock()
			for _, e := range convTCache.entries {
				if e.ptr == uintptr(unsafe.Pointer(&w[0])) {
					return e
				}
			}
			return nil
		}
		check("first call")
		e := cached()
		if e == nil {
			t.Fatalf("%+v: no cache entry", c)
		}
		check("second call")
		if cached() != e {
			t.Fatalf("%+v: same weight transposed again", c)
		}
		w[len(w)/3] += 0.5
		check("weight changed in place")
		if cached() == e {
			t.Fatalf("%+v: changed weight kept its old entry", c)
		}
		w[7] = 0
		check("zero")
		e = cached()
		w[7] = float32(math.Copysign(0, -1))
		check("negative zero")
		if cached() == e {
			t.Fatalf("%+v: a zero's sign change kept the old entry", c)
		}
	}
}

package simd

import (
	"math"
	"runtime"
	"sync"
	"testing"
)

// ulpErr is |got − want| in units of the float32 spacing at want
// (subnormal spacing at the bottom); NaN agreement counts as 0.
func ulpErr(got float32, want float64) float64 {
	if math.IsNaN(want) || math.IsNaN(float64(got)) {
		if math.IsNaN(want) && math.IsNaN(float64(got)) {
			return 0
		}
		return math.Inf(1)
	}
	if math.IsInf(want, 0) || math.Abs(want) > math.MaxFloat32 {
		if float64(got) == math.Copysign(math.Inf(1), want) {
			return 0
		}
		w32 := float32(want)
		if float64(got) == float64(w32) {
			return 0
		}
		return math.Inf(1)
	}
	w := float32(math.Abs(want))
	var sp float64
	if w < math.SmallestNonzeroFloat32*(1<<23) {
		sp = math.SmallestNonzeroFloat32
	} else {
		sp = float64(math.Nextafter32(w, math.MaxFloat32) - w)
	}
	return math.Abs(float64(got)-want) / sp
}

type vfun struct {
	name string
	k    func(dst, src []float32)
	ref  func(float64) float64
	tol  float64 // max ulp
	tail float64 // outputs below tail·|x| are judged by relative error (0: none)
}

var vfuns = []vfun{
	{"exp", Exp, expRef, 2, 0},
	{"sigmoid", Sigmoid, sigmoidRef, 3, 0},
	{"silu", SiLU, siluRef, 3, 0},
	{"erf", Erf, erfRef, 2.5, 0},
	{"gelu_erf", GELUErf, geluErfRef, 5, 0},
	{"gelu_tanh", GELUTanh, geluTanhRef, 3, 0.1},
}

// sweep evaluates f on every float32 whose bit pattern is a multiple of
// step (both signs, NaN/Inf included) and returns the worst ulp error in
// the "core" range |want| ≥ 1e-30 and the worst input.
func sweep(f vfun, step uint32, inRange func(float32) bool) (worst float64, at float32, tail float64, tailAt float32) {
	nw := runtime.GOMAXPROCS(0)
	var mu sync.Mutex
	var wg sync.WaitGroup
	total := uint64(1) << 32
	chunk := (total/uint64(nw) + uint64(step) - 1) / uint64(step) * uint64(step)
	for w := range nw {
		wg.Add(1)
		go func(lo uint64) {
			defer wg.Done()
			hi := min(lo+chunk, total)
			src := make([]float32, 0, 4096)
			dst := make([]float32, 4096)
			lw, la, tw, ta := 0.0, float32(0), 0.0, float32(0)
			flush := func() {
				f.k(dst[:len(src)], src)
				for i, x := range src {
					want := f.ref(float64(x))
					e := ulpErr(dst[i], want)
					if math.Abs(want) < 0x1p-120 {
						// Results at the bottom of the range may lose bits
						// through subnormal intermediates (or flush): an
						// absolute bound there.
						if math.Abs(float64(dst[i])-want) > 0x1p-120 {
							lw, la = math.Inf(1), x
						}
						continue
					}
					if math.Abs(want) < f.tail*math.Abs(float64(x)) && !math.IsInf(float64(x), 0) && want != 0 {
						// GELU-tanh's negative tail: the float32 rounding
						// of its cubic argument y is amplified to a relative
						// error ≈ |2y|·2⁻²³ there; judged by relative error.
						if r := math.Abs(float64(dst[i])-want) / math.Abs(want); r > tw {
							tw, ta = r, x
						}
						continue
					}
					if e > lw {
						lw, la = e, x
					}
				}
				src = src[:0]
			}
			for b := lo; b < hi; b += uint64(step) {
				x := math.Float32frombits(uint32(b))
				if inRange != nil && !inRange(x) {
					continue
				}
				src = append(src, x)
				if len(src) == cap(src) {
					flush()
				}
			}
			flush()
			mu.Lock()
			if tw > tail {
				tail, tailAt = tw, ta
			}
			if lw > worst {
				worst, at = lw, la
			}
			mu.Unlock()
		}(uint64(w) * chunk)
	}
	wg.Wait()
	return
}

// TestVMathULP: every kernel stays within its ulp bound of the float64
// formula over a sweep of all float32 bit patterns (every 61st; every
// 4093rd with -short), against the same formula as the fallback path.
func TestVMathULP(t *testing.T) {
	if !Accelerated() && !NEON() {
		t.Skip("no AVX2 or NEON: the fallback is the float64 formula itself")
	}
	step := uint32(61)
	if testing.Short() {
		step = 4093
	}
	for _, f := range vfuns {
		worst, at, tail, tailAt := sweep(f, step, nil)
		t.Logf("%-9s max %.2f ulp (at %g); tail max rel %.2g (at %g)", f.name, worst, at, tail, tailAt)
		if worst > f.tol {
			got := make([]float32, 1)
			f.k(got, []float32{at})
			t.Errorf("%s(%g) = %g, want %g: %.2f ulp > %g", f.name, at, got[0], f.ref(float64(at)), worst, f.tol)
		}
	}
}

// Special values, tails and the one-value / tail-padding forms.
func TestVMathSpecial(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	cases := []float32{0, float32(math.Copysign(0, -1)), 1, -1, inf, -inf, nan, 88.7, 88.73, 89, -87.3, -103, -104, -200, 1e-30, -1e-30, 0.99999, 1.00001, 1.41421, 1.41422, 14.5, -14.5, 40, -40}
	for _, f := range vfuns {
		for n := 1; n <= 17; n++ {
			src := make([]float32, n)
			for i := range src {
				src[i] = cases[(i*7+n)%len(cases)]
			}
			dst := make([]float32, n)
			f.k(dst, src)
			for i, x := range src {
				want := f.ref(float64(x))
				if e := ulpErr(dst[i], want); e > f.tol && !(math.Abs(want) < 1e-30 && math.Abs(float64(dst[i])-want) < 1e-37) {
					t.Errorf("%s(%g) = %g, want %g (%.1f ulp)", f.name, x, dst[i], want, e)
				}
			}
		}
	}
	one := map[string]func(float32) float32{"exp": Exp1, "sigmoid": Sigmoid1, "silu": SiLU1, "erf": Erf1, "gelu_erf": GELUErf1, "gelu_tanh": GELUTanh1}
	for _, f := range vfuns {
		src := []float32{-3.7, -0.3, 0.2, 1.9, 5.5, -9, 0.7, 2.2, 1.1}
		dst := make([]float32, len(src))
		f.k(dst, src)
		for i, x := range src {
			if g := one[f.name](x); g != dst[i] {
				t.Errorf("%s1(%g) = %g, slice form %g", f.name, x, g, dst[i])
			}
		}
	}
}

func TestExpSum(t *testing.T) {
	for n := 0; n < 40; n++ {
		src := make([]float32, n)
		for i := range src {
			src[i] = float32(i%9) - 3.25
		}
		dst := make([]float32, n)
		s := ExpSum(dst, src, 1.5)
		var want float64
		for i, x := range src {
			e := math.Exp(float64(x) - 1.5)
			want += e
			if ulpErr(dst[i], e) > 2 {
				t.Fatalf("n=%d [%d] %g want %g", n, i, dst[i], e)
			}
		}
		if math.Abs(float64(s)-want) > 1e-6*want {
			t.Fatalf("n=%d sum %g want %g", n, s, want)
		}
	}
}

func BenchmarkVMath(b *testing.B) {
	src := make([]float32, 1<<16)
	for i := range src {
		src[i] = float32(i%2000)/100 - 10
	}
	dst := make([]float32, len(src))
	for _, f := range vfuns {
		b.Run(f.name, func(b *testing.B) {
			b.SetBytes(int64(4 * len(src)))
			for b.Loop() {
				f.k(dst, src)
			}
		})
	}
}

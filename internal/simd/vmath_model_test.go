package simd

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// The lane models of vmath_model.go against the AVX2 kernels (amd64 with
// AVX2) and the NEON kernels (arm64; elsewhere the models themselves, which
// checks the glue), bit for bit; NaNs only need to agree on being NaN.

func TestFMA32(t *testing.T) {
	rng := rand.New(rand.NewPCG(31, 32))
	exact := func(x, y, z float32) float32 {
		// Exact at 300 bits for these ranges; Float32 rounds to nearest even,
		// subnormals included.
		p := new(big.Float).SetPrec(300)
		p.Mul(big.NewFloat(float64(x)), big.NewFloat(float64(y)))
		p.Add(p, big.NewFloat(float64(z)))
		f, _ := p.Float32()
		return f
	}
	for i := range 400000 {
		var x, y, z float32
		switch i % 4 {
		case 0: // random bit patterns in a moderate range
			x = math.Float32frombits(rng.Uint32()&0x3fffffff | 0x20000000)
			y = math.Float32frombits(rng.Uint32()&0x3fffffff | 0x20000000)
			z = math.Float32frombits(rng.Uint32()&0x3fffffff | 0x20000000)
		case 1: // near cancellation
			x, y = float32(rng.NormFloat64()), float32(rng.NormFloat64())
			z = -float32(x * y)
		case 2: // x·y of up to 26 bits (often a float32 tie), nudged by a tiny z
			x = float32(1 + float64(rng.IntN(1<<12))/(1<<12))
			y = float32(1 + float64(rng.IntN(1<<12))/(1<<12))
			z = float32(rng.NormFloat64() * 0x1p-45 * float64(rng.IntN(2)))
		default: // subnormal results
			x = float32(rng.NormFloat64()) * 1e-20
			y = float32(rng.NormFloat64()) * 1e-20
			z = float32(rng.NormFloat64()) * 1e-39
		}
		got, want := fma32(x, y, z), exact(x, y, z)
		if math.Float32bits(got) != math.Float32bits(want) && !(got == 0 && want == 0) {
			t.Fatalf("fma32(%g, %g, %g) = %g (%#08x), exact %g (%#08x)", x, y, z, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}
}

func sameBits(a, b float32) bool {
	return math.Float32bits(a) == math.Float32bits(b) || (a != a && b != b)
}

type laneKernel struct {
	name       string
	avx2, neon func(dst, src *float32, n int)
	model      func(float32) float32
}

var laneKernels = []laneKernel{
	{"exp", expAVX2, expNEON, expM},
	{"sigmoid", sigmoidAVX2, sigmoidNEON, sigmoidM},
	{"silu", siluAVX2, siluNEON, siluM},
	{"erf", erfAVX2, erfNEON, erfM},
	{"gelu_erf", geluErfAVX2, geluErfNEON, geluErfM},
	{"gelu_tanh", geluTanhAVX2, geluTanhNEON, geluTanhM},
}

// vmathInputs: every float32 bit pattern that is a multiple of step (NaN,
// ±Inf, subnormals included), the specials, and values around the
// kernels' branch points.
func vmathInputs(step uint32) []float32 {
	var x []float32
	for b := uint64(0); b < 1<<32; b += uint64(step) {
		x = append(x, math.Float32frombits(uint32(b)))
	}
	x = append(x, 0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()),
		88.7, 88.72, 88.73, 88.8, 89, -87.3, -103, -103.9, -104, -104.1, -200, 1, -1, 0.99999994, 1.0000001,
		-0.5, -0.50000006, 10, 10.000001, 14.5, -14.5, 14.500001, -14.500001, 1.4142135, 1.4142137, -1.4142135, -0.70710677)
	rng := rand.New(rand.NewPCG(33, 34))
	for range 200000 {
		x = append(x, float32(rng.NormFloat64()*4))
	}
	for len(x)%8 != 0 {
		x = append(x, 0.5)
	}
	return x
}

func vmathStep() uint32 {
	if testing.Short() {
		return 40961
	}
	return 4093
}

func checkLanes(t *testing.T, name string, x, got []float32, model func(float32) float32) {
	t.Helper()
	bad := 0
	for i, v := range x {
		if want := model(v); !sameBits(got[i], want) {
			if bad < 5 {
				t.Errorf("%s(%g = %#08x): kernel %g (%#08x), model %g (%#08x)", name, v, math.Float32bits(v), got[i], math.Float32bits(got[i]), want, math.Float32bits(want))
			}
			bad++
		}
	}
	if bad > 0 {
		t.Errorf("%s: %d of %d lanes differ", name, bad, len(x))
	}
}

// The models are the AVX2 kernels, lane for lane.
func TestVMathModelMatchesAVX2(t *testing.T) {
	if !useAVX2 {
		t.Skip("no AVX2 kernels here")
	}
	x := vmathInputs(vmathStep())
	got := make([]float32, len(x))
	for _, k := range laneKernels {
		k.avx2(&got[0], &x[0], len(x))
		checkLanes(t, k.name+" AVX2", x, got, k.model)
	}
}

// The NEON kernels are the models, lane for lane (on arm64 the assembly).
func TestNEONVMathMatchesModel(t *testing.T) {
	t.Logf("NEON assembly: %v", useNEON)
	x := vmathInputs(vmathStep())
	got := make([]float32, len(x))
	for _, k := range laneKernels {
		k.neon(&got[0], &x[0], len(x))
		checkLanes(t, k.name+" NEON", x, got, k.model)
	}
}

// expSum's kernels against the model: the exps and the 8-lane sum.
func TestExpSumKernelsMatchModel(t *testing.T) {
	rng := rand.New(rand.NewPCG(35, 36))
	type ks struct {
		name string
		k    func(dst, src *float32, n int, sub float32) float32
	}
	kernels := []ks{{"NEON", expSumNEON}}
	if useAVX2 {
		kernels = append(kernels, ks{"AVX2", expSumAVX2})
	}
	for _, n := range []int{8, 16, 24, 64, 200, 1024} {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 5)
		}
		x[n/2] = float32(math.Inf(-1))
		sub := float32(rng.NormFloat64())
		want := make([]float32, n)
		ws := expSumM(&want[0], &x[0], n, sub)
		for _, k := range kernels {
			got := make([]float32, n)
			gs := k.k(&got[0], &x[0], n, sub)
			checkLanes(t, "expSum "+k.name, x, got, func(v float32) float32 { return expM(float32(v - sub)) })
			if !sameBits(gs, ws) {
				t.Errorf("expSum %s n=%d: sum %g (%#08x), model %g (%#08x)", k.name, n, gs, math.Float32bits(gs), ws, math.Float32bits(ws))
			}
		}
	}
}

// The public functions give the models' bits at every position and
// length (whole vectors, padded tails, the one-value forms) where a vector
// path runs; ExpSum's sum is the kernel's over the whole vectors plus the
// padded tail's.
func TestVMathPublicGiveModelBits(t *testing.T) {
	if !useAVX2 && !useNEON {
		t.Skip("no vector path: the float64 formulas run")
	}
	pub := map[string]func(dst, src []float32){"exp": Exp, "sigmoid": Sigmoid, "silu": SiLU, "erf": Erf, "gelu_erf": GELUErf, "gelu_tanh": GELUTanh}
	one := map[string]func(float32) float32{"exp": Exp1, "sigmoid": Sigmoid1, "silu": SiLU1, "erf": Erf1, "gelu_erf": GELUErf1, "gelu_tanh": GELUTanh1}
	rng := rand.New(rand.NewPCG(37, 38))
	for n := 1; n < 40; n++ {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 6)
		}
		for _, k := range laneKernels {
			got := make([]float32, n)
			pub[k.name](got, x)
			checkLanes(t, k.name, x, got, k.model)
			for i, v := range x {
				if g := one[k.name](v); !sameBits(g, got[i]) {
					t.Errorf("%s1(%g) = %g, slice form %g", k.name, v, g, got[i])
				}
			}
		}
		sub := float32(rng.NormFloat64())
		got := make([]float32, n)
		s := ExpSum(got, x, sub)
		checkLanes(t, "ExpSum", x, got, func(v float32) float32 { return expM(float32(v - sub)) })
		n8 := n &^ 7
		var ws float32
		if n8 > 0 {
			ws = expSumM(&make([]float32, n8)[0], &x[0], n8, sub)
		}
		if n8 < n {
			b := vconst[39]
			copy(b[:], x[n8:])
			ws += expSumM(&b[0], &b[0], 8, sub)
		}
		if !sameBits(s, ws) {
			t.Errorf("ExpSum n=%d: %g, model %g", n, s, ws)
		}
	}
}

// The NEON row helpers and MulAdd called directly (the public path holds
// them to the loops in TestRowOpsMatchLoops / TestMulAddMatchesLoop).
func TestNEONRowKernels(t *testing.T) {
	rng := rand.New(rand.NewPCG(39, 40))
	for _, n := range []int{4, 8, 12, 64, 100} {
		x, y, z := neonRand(rng, n), neonRand(rng, n), neonRand(rng, n)
		s := float32(rng.Float64() + 0.1)
		a := append([]float32(nil), x...)
		mulScalarNEON(&a[0], n, s)
		b := append([]float32(nil), x...)
		divScalarNEON(&b[0], n, s)
		c := append([]float32(nil), x...)
		addToNEON(&c[0], &y[0], n)
		d := append([]float32(nil), x...)
		mulAddNEON(&d[0], &y[0], &z[0], n)
		m := x[0]
		for i := range x {
			if !bitsEq(a[i], x[i]*s) || !bitsEq(b[i], x[i]/s) || !bitsEq(c[i], x[i]+y[i]) || !bitsEq(d[i], x[i]+float32(y[i]*z[i])) {
				t.Fatalf("n=%d [%d]: mul %g div %g add %g muladd %g", n, i, a[i], b[i], c[i], d[i])
			}
			m = max(m, x[i])
		}
		if got := maxNEON(&x[0], n); got != m {
			t.Fatalf("n=%d: maxNEON %g, want %g", n, got, m)
		}
	}
}

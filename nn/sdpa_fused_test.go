package nn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/simd"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The fused CPU kernel gives the materialised path's bits: query counts
// below and above the 16-row switch, odd key counts and head sizes, the
// three scale modes and broadcast masks (with -Inf entries).
func TestSDPAFusedMatchesMaterialised(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	mk := func(dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		x, err := tensor.New(v, dims, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	type tc struct{ B, NH, Sq, Sk, D int }
	cases := []tc{{2, 3, 37, 29, 8}, {1, 2, 5, 70, 12}, {2, 2, 1, 9, 64}, {1, 3, 16, 130, 20}, {1, 1, 100, 33, 64}}
	for _, c := range cases {
		q, k, v := mk(c.B, c.NH, c.Sq, c.D), mk(c.B, c.NH, c.Sk, c.D), mk(c.B, c.NH, c.Sk, c.D)
		if !ops.SDPAFusedOK(q, k, v) {
			if simd.Accelerated() || simd.NEON() {
				t.Fatalf("%+v: SDPAFusedOK false with AVX2 / NEON", c)
			}
			t.Skip("fused CPU attention needs AVX2 or NEON")
		}
		m2 := mk(c.Sq, c.Sk)
		h := tensor.MustSlice[float32](m2)
		for i := 0; i < len(h); i += 7 {
			h[i] = float32(math.Inf(-1))
		}
		masks := []*tensor.Tensor{nil, m2, mk(c.NH, c.Sq, c.Sk), mk(c.B, 1, c.Sq, c.Sk), mk(1, 1, 1, c.Sk)}
		for mi, m := range masks {
			for _, scale := range []float64{0, 1, 0.3} {
				SDPAFusedCPU = false
				want, err := SDPAScaled(q, k, v, m, scale)
				SDPAFusedCPU = true
				if err != nil {
					t.Fatal(err)
				}
				got, err := SDPAScaled(q, k, v, m, scale)
				if err != nil {
					t.Fatal(err)
				}
				if !got.Shape().Equal(want.Shape()) {
					t.Fatalf("%+v: shape %v, want %v", c, got.Shape(), want.Shape())
				}
				a, b := tensor.MustSlice[float32](got), tensor.MustSlice[float32](want)
				for i := range b {
					if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
						t.Fatalf("%+v mask %d scale %g: element %d: %g, materialised %g", c, mi, scale, i, a[i], b[i])
					}
				}
			}
		}
	}
}

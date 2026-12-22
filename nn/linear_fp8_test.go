package nn

import (
	"math"
	"math/rand"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Weight-only (per-tensor WScale) and block-scaled FP8 Linears against the
// F32 Linear of the dequantized weight, rank-3 input, decode and prefill
// row counts.
func TestLinearFP8MatchesDequantized(t *testing.T) {
	const in, out = 64, 48
	rng := rand.New(rand.NewSource(5))
	codes := make([]float32, out*in)
	for i := range codes {
		codes[i] = dtype.F8FromF32(float32(rng.NormFloat64() * 40)).ToF32()
	}
	wf, _ := tensor.New(codes, []int{out, in}, device.CPU())
	w8, err := ops.Cast(wf, dtype.F8E4M3)
	if err != nil {
		t.Fatal(err)
	}
	bias := make([]float32, out)
	for i := range bias {
		bias[i] = float32(rng.NormFloat64())
	}
	b, _ := tensor.New(bias, []int{out}, device.CPU())
	blockScale := []float32{0.01, 0.02, 0.03, 0.04, 0.05, 0.06} // (3, 2) blocks of 16 × 32
	for _, mode := range []string{"weight-only", "block"} {
		l := &Linear{W: w8, B: b, inFeatures: in, outFeatures: out}
		dq := make([]float32, out*in)
		if mode == "weight-only" {
			l.F8WeightOnly, l.WScale = true, 0.37
			for i, c := range codes {
				dq[i] = c * 0.37
			}
		} else {
			l.WBlockScale, _ = tensor.New(blockScale, []int{3, 2}, device.CPU())
			l.WBlock = [2]int{16, 32}
			for i, c := range codes {
				dq[i] = c * blockScale[(i/in/16)*2+(i%in)/32]
			}
		}
		wd, _ := tensor.New(dq, []int{out, in}, device.CPU())
		ref := &Linear{W: wd, B: b, inFeatures: in, outFeatures: out}
		for _, rows := range []int{1, 20} {
			xs := make([]float32, 2*rows*in)
			for i := range xs {
				xs[i] = float32(rng.NormFloat64())
			}
			x, _ := tensor.New(xs, []int{2, rows, in}, device.CPU())
			got, err := l.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			want, err := ref.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			if !got.Shape().Equal(want.Shape()) {
				t.Fatalf("%s: shape %v, want %v", mode, got.Shape(), want.Shape())
			}
			g, w := tensor.MustSlice[float32](got), tensor.MustSlice[float32](want)
			for i := range w {
				if math.Abs(float64(g[i]-w[i])) > 1e-4*(1+math.Abs(float64(w[i]))) {
					t.Fatalf("%s rows %d element %d: %g, want %g", mode, rows, i, g[i], w[i])
				}
			}
		}
	}
}

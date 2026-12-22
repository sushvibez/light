//go:build !nocuda && cgo

package ops_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// RowLinearF32's kernel against the composed ops on the CPU: with and
// without the residual, the LayerNorm and the GELU, one to four weights
// (Parler-TTS's widths and some that leave partial blocks).
func TestRowLinearF32CUDA(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(21, 22))
	cpu := device.CPU()
	up := func(x *tensor.Tensor) *tensor.Tensor {
		if x == nil {
			return nil
		}
		g, err := x.To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	for _, c := range []struct {
		K       int
		Ns      []int
		r, ln   bool
		gelu    bool
		comment string
	}{
		{1024, []int{1024, 1024, 1024}, true, true, false, "q, k, v"},
		{1024, []int{4096}, true, true, true, "fc1"},
		{4096, []int{1024}, false, false, false, "fc2"},
		{1024, []int{9792}, true, true, false, "heads"},
		{64, []int{5, 3, 17, 1}, false, true, false, "four small"},
		{20, []int{7}, true, false, true, "narrow"},
	} {
		x := randTensor(t, rng, []int{1, c.K}, 1, cpu, dtype.F32)
		var r, gr *tensor.Tensor
		var ln, gln *ops.RowLN
		if c.r {
			r = randTensor(t, rng, []int{1, c.K}, 1, cpu, dtype.F32)
			gr = up(r)
		}
		if c.ln {
			ln = &ops.RowLN{Gamma: randTensor(t, rng, []int{c.K}, 1, cpu, dtype.F32),
				Beta: randTensor(t, rng, []int{c.K}, 1, cpu, dtype.F32), Eps: 1e-5}
			gln = &ops.RowLN{Gamma: up(ln.Gamma), Beta: up(ln.Beta), Eps: ln.Eps}
		}
		var ws, gws []*tensor.Tensor
		for _, n := range c.Ns {
			w := randTensor(t, rng, []int{n, c.K}, float32(1/math.Sqrt(float64(c.K))), cpu, dtype.F32)
			ws, gws = append(ws, w), append(gws, up(w))
		}
		h, want, err := ops.RowLinearF32(x, r, ln, ws, c.gelu)
		if err != nil {
			t.Fatal(err)
		}
		gh, got, err := ops.RowLinearF32(up(x), gr, gln, gws, c.gelu)
		if err != nil {
			t.Fatal(err)
		}
		if d := h3Max(f32(t, gh), f32(t, h)); d != 0 {
			t.Errorf("%s: residual differs by %.3g", c.comment, d)
		}
		for i := range want {
			w := f32(t, want[i])
			m := 0.0
			for _, v := range w {
				m = math.Max(m, math.Abs(float64(v)))
			}
			if d := h3Max(f32(t, got[i]), w); d > 2e-6*m {
				t.Errorf("%s: output %d max |diff| %.3g (max %.3g)", c.comment, i, d, m)
			}
		}
	}
}

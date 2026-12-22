//go:build !nocuda && cgo

package nn_test

import (
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// ForwardMixed16 on Mixed16Input's rounding equals Forward on the F32
// input bit for bit (the same cast and GEMM), with and without a bias.
func TestForwardMixed16MatchesForward(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	gpu, err := device.CUDA(0)
	if err != nil {
		t.Skip(err)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	in, out := 96, 40
	for _, bias := range []bool{false, true} {
		var l *nn.Linear
		if err := nn.WithWeightStorage16Mixed(dtype.BF16, func() (err error) {
			l, err = nn.NewLinearUninit(in, out, bias, dtype.F32, gpu)
			return
		}); err != nil {
			t.Fatal(err)
		}
		fill := func(dst *tensor.Tensor) {
			n := dst.NumElements()
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rng.NormFloat64())
			}
			src, err := tensor.New(v, dst.Shape().Dims(), device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			if src, err = ops.Cast(src, dst.DType()); err != nil {
				t.Fatal(err)
			}
			if err := dst.CopyFrom(src); err != nil {
				t.Fatal(err)
			}
		}
		fill(l.W)
		if l.B != nil {
			fill(l.B)
		}
		xv := make([]float32, 2*7*in)
		for i := range xv {
			xv[i] = float32(rng.NormFloat64())
		}
		x, err := tensor.New(xv, []int{2, 7, in}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if x, err = x.To(gpu); err != nil {
			t.Fatal(err)
		}
		want, err := l.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		xr, err := l.Mixed16Input(x)
		if err != nil || xr == nil {
			t.Fatalf("Mixed16Input: %v, %v", xr, err)
		}
		got, err := l.ForwardMixed16(xr)
		if err != nil {
			t.Fatal(err)
		}
		if !got.Shape().Equal(want.Shape()) {
			t.Fatalf("shape %v, want %v", got.Shape(), want.Shape())
		}
		g, _ := got.To(device.CPU())
		w, _ := want.To(device.CPU())
		gs, ws := tensor.MustSlice[float32](g), tensor.MustSlice[float32](w)
		for i := range gs {
			if gs[i] != ws[i] {
				t.Fatalf("bias=%v: element %d: %g, Forward %g", bias, i, gs[i], ws[i])
			}
		}

		// A LoRA side path is applied on the 16-bit path too (it was
		// dropped before 2026-12-01): ForwardMixed16 with the adapter ≈
		// Forward with it (the adapter sees the BF16-rounded input there).
		av, bv := make([]float32, 3*in), make([]float32, out*3)
		for i := range av {
			av[i] = float32(rng.NormFloat64())
		}
		for i := range bv {
			bv[i] = float32(rng.NormFloat64())
		}
		a, _ := tensor.New(av, []int{3, in}, device.CPU())
		b, _ := tensor.New(bv, []int{out, 3}, device.CPU())
		lr, err := nn.NewLoRA(a, b, 0.5, gpu)
		if err != nil {
			t.Fatal(err)
		}
		l.LoRA = lr
		wantL, err := l.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		gotL, err := l.ForwardMixed16(xr)
		if err != nil {
			t.Fatal(err)
		}
		gl, _ := gotL.To(device.CPU())
		wl, _ := wantL.To(device.CPU())
		gls, wls := tensor.MustSlice[float32](gl), tensor.MustSlice[float32](wl)
		md, mdelta, ma := 0.0, 0.0, 0.0
		for i := range gls {
			md = max(md, abs64(float64(gls[i]-wls[i])))
			mdelta = max(mdelta, abs64(float64(wls[i]-ws[i])))
			ma = max(ma, abs64(float64(wls[i])))
		}
		t.Logf("bias=%v LoRA: Mixed16 vs Forward %.3g (LoRA moves the output %.3g, max |y| %.3g)", bias, md, mdelta, ma)
		if md > 0.02*ma || mdelta < 1 {
			t.Errorf("bias=%v: LoRA on the 16-bit path differs by %.3g (adapter delta %.3g)", bias, md, mdelta)
		}
	}
}

func abs64(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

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

// TestConv2dBF16CPU: the CPU's BF16 convolution is the F32 one on the BF16
// values, rounded to BF16 once (bit for bit), with an F32 or a BF16 bias,
// strides, padding, dilation and a batch; against the F32 convolution of
// the unrounded inputs it stays within BF16's rounding of inputs and output.
func TestConv2dBF16CPU(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	cpu := device.CPU()
	rnd := func(dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		x, err := tensor.New(v, dims, cpu)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	cast := func(x *tensor.Tensor, dt dtype.DType) *tensor.Tensor {
		y, err := ops.Cast(x, dt)
		if err != nil {
			t.Fatal(err)
		}
		return y
	}
	f32 := func(x *tensor.Tensor) []float32 { return tensor.MustSlice[float32](cast(x, dtype.F32)) }
	for _, c := range []struct {
		N, Cin, H, W, Cout, k, s, pad, dil int
		bf16Bias                           bool
	}{
		{1, 4, 9, 7, 8, 3, 1, 1, 1, false},
		{2, 13, 16, 12, 70, 3, 1, 1, 1, true},
		{1, 4, 8, 8, 32, 1, 1, 0, 1, false},
		{1, 6, 11, 10, 5, 3, 2, 1, 1, false},
		{1, 3, 12, 12, 4, 3, 1, 2, 2, true},
	} {
		x, w, b := rnd(c.N, c.Cin, c.H, c.W), rnd(c.Cout, c.Cin, c.k, c.k), rnd(c.Cout)
		xb, wb := cast(x, dtype.BF16), cast(w, dtype.BF16)
		bb := b
		if c.bf16Bias {
			bb = cast(b, dtype.BF16)
		}
		st, pd, dl := [2]int{c.s, c.s}, [2]int{c.pad, c.pad}, [2]int{c.dil, c.dil}
		got, err := ops.Conv2dDilated(xb, wb, bb, st, pd, dl, 1)
		if err != nil {
			t.Fatal(err)
		}
		if got.DType() != dtype.BF16 {
			t.Fatalf("%+v: output %v", c, got.DType())
		}
		// The same convolution in F32 on the rounded values.
		bw := b
		if c.bf16Bias {
			bw = cast(bb, dtype.F32)
		}
		ref, err := ops.Conv2dDilated(cast(xb, dtype.F32), cast(wb, dtype.F32), bw, st, pd, dl, 1)
		if err != nil {
			t.Fatal(err)
		}
		want := f32(cast(ref, dtype.BF16))
		g := f32(got)
		for i := range want {
			if g[i] != want[i] {
				t.Fatalf("%+v: out[%d] = %v, F32 on the BF16 values then rounded %v", c, i, g[i], want[i])
			}
		}
		// Against F32 on the unrounded inputs.
		full, err := ops.Conv2dDilated(x, w, b, st, pd, dl, 1)
		if err != nil {
			t.Fatal(err)
		}
		fv := tensor.MustSlice[float32](full)
		var worst, scale float64
		for i := range fv {
			worst = math.Max(worst, math.Abs(float64(g[i]-fv[i])))
			scale = math.Max(scale, math.Abs(float64(fv[i])))
		}
		t.Logf("%+v: BF16 vs F32 max |diff| %.3g of values up to %.3g", c, worst, scale)
		if worst > 2e-2*scale {
			t.Errorf("%+v: BF16 vs F32 max |diff| %.3g of %.3g", c, worst, scale)
		}
	}
}

// TestGroupNormUpsampleBF16CPU: the CPU's BF16 group norm is the F32 one on
// the BF16 values rounded once (bit for bit), and the nearest upsampling
// copies the BF16 values.
func TestGroupNormUpsampleBF16CPU(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	cpu := device.CPU()
	rnd := func(scale float64, dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(scale * rng.NormFloat64())
		}
		x, err := tensor.New(v, dims, cpu)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	cast := func(x *tensor.Tensor, dt dtype.DType) *tensor.Tensor {
		y, err := ops.Cast(x, dt)
		if err != nil {
			t.Fatal(err)
		}
		return y
	}
	f32 := func(x *tensor.Tensor) []float32 { return tensor.MustSlice[float32](cast(x, dtype.F32)) }
	x := cast(rnd(3, 2, 32, 5, 7), dtype.BF16)
	g, b := cast(rnd(1, 32), dtype.BF16), cast(rnd(1, 32), dtype.BF16)
	got, err := ops.GroupNorm(x, g, b, 8, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := ops.GroupNorm(cast(x, dtype.F32), cast(g, dtype.F32), cast(b, dtype.F32), 8, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	gv, wv := f32(got), f32(cast(ref, dtype.BF16))
	for i := range wv {
		if gv[i] != wv[i] {
			t.Fatalf("group norm: out[%d] = %v, F32 then rounded %v", i, gv[i], wv[i])
		}
	}
	up, err := ops.UpsampleNearest(x, [2]int{2, 3})
	if err != nil {
		t.Fatal(err)
	}
	upRef, err := ops.UpsampleNearest(cast(x, dtype.F32), [2]int{2, 3})
	if err != nil {
		t.Fatal(err)
	}
	if up.DType() != dtype.BF16 {
		t.Fatalf("upsample: %v", up.DType())
	}
	uv, rv := f32(up), tensor.MustSlice[float32](upRef)
	for i := range rv {
		if uv[i] != rv[i] {
			t.Fatalf("upsample: out[%d] = %v, want %v", i, uv[i], rv[i])
		}
	}
}

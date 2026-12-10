package models

import (
	"math/rand/v2"
	"testing"

	"light/device"
	"light/dtype"
	"light/tensor"
)

func cnRandT(t *testing.T, rng *rand.Rand, dims ...int) *tensor.Tensor {
	t.Helper()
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

// A ControlNet loaded at F16 ("light restyle -depth" asks F16 off the CPU)
// keeps every layer at the dtype the encoder copy got: NewSDUNet builds an
// F16 request at F32, and the control-image embedding and zero convs used
// to stay at F16 behind it ("Conv2d: dtype mismatch input vs weight (F32
// vs F16)"). Its residuals match the F32 load.
func TestSDControlNetF16RequestOneDType(t *testing.T) {
	const repo = "testdata/sdxl-tiny-pipe"
	dev := device.CPU()
	want, err := loadSDControlNetDir(repo, "controlnet", dtype.F32, dev)
	if err != nil {
		t.Fatal(err)
	}
	c, err := loadSDControlNetDir(repo, "controlnet", dtype.F16, dev)
	if err != nil {
		t.Fatal(err)
	}
	dt := c.DType()
	convs := []*tensor.Tensor{c.condIn.Weight, c.condOut.Weight, c.mid.Weight}
	for _, b := range c.condBlks {
		convs = append(convs, b.Weight)
	}
	for _, b := range c.down {
		convs = append(convs, b.Weight)
	}
	for i, w := range convs {
		if w.DType() != dt {
			t.Fatalf("conv %d at %v, the encoder at %v", i, w.DType(), dt)
		}
	}
	rng := rand.New(rand.NewPCG(5, 16))
	lat, temb, ctx := cnRandT(t, rng, 1, 4, 8, 8), cnRandT(t, rng, 1, 32), cnRandT(t, rng, 1, 5, 64)
	add, cond := cnRandT(t, rng, 1, 80), cnRandT(t, rng, 1, 3, 16, 16)
	run := func(n *SDControlNet) ([]*tensor.Tensor, *tensor.Tensor) {
		var in []*tensor.Tensor
		for _, x := range []*tensor.Tensor{lat, temb, ctx, add, cond} {
			y, err := castNil(x, n.DType())
			if err != nil {
				t.Fatal(err)
			}
			in = append(in, y)
		}
		d, m, err := n.Forward(in[0], in[1], in[2], in[3], in[4], 0.8)
		if err != nil {
			t.Fatal(err)
		}
		for i := range d {
			if d[i], err = castNil(d[i], dtype.F32); err != nil {
				t.Fatal(err)
			}
		}
		if m, err = castNil(m, dtype.F32); err != nil {
			t.Fatal(err)
		}
		return d, m
	}
	gd, gm := run(c)
	wd, wm := run(want)
	for i := range wd {
		relCompare(t, "down residual", gd[i], wd[i], 1e-3)
	}
	relCompare(t, "mid residual", gm, wm, 1e-3)
}

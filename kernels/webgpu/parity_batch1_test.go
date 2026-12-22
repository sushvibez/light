//go:build !nowebgpu

package webgpu_test

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// CPU vs WebGPU for the elementwise and layout kernels added together:
// erf, recip, mish, hard_sigmoid, hard_swish, sign, elu, powf, maximum,
// minimum, flip, roll, tril, triu; dropout by its statistics.
func TestBatch1UnaryParity(t *testing.T) {
	cpu := device.CPU()
	n := 7 * 111
	vals := randF32(n, 70)
	for i := range vals {
		vals[i] *= 6 // reach the hard_sigmoid knees and mish's tails
	}
	vals[0], vals[1], vals[2] = 0, 25, -25
	a := mustNew(t, vals, []int{7, 111}, cpu)
	at, err := a.Transpose(0, 1) // non-contiguous input
	if err != nil {
		t.Fatal(err)
	}
	nz := make([]float32, n)
	for i, v := range randF32(n, 71) {
		nz[i] = v
		if math.Abs(float64(v)) < 0.05 {
			nz[i] = 0.5
		}
	}
	anz := mustNew(t, nz, []int{7, 111}, cpu)
	for name, fn := range map[string]func(*tensor.Tensor) (*tensor.Tensor, error){
		"erf": ops.Erf, "mish": ops.Mish, "hard_sigmoid": ops.HardSigmoid, "hard_swish": ops.HardSwish, "sign": ops.Sign,
		"elu":      func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.ELU(x, 0.7) },
		"powf_int": func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.PowScalar(x, 3) },
		"powf_0":   func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.PowScalar(x, 0) },
	} {
		t.Run(name, func(t *testing.T) { parity1(t, name, a, fn, 1e-4) })
		t.Run(name+"_strided", func(t *testing.T) { parity1(t, name, at, fn, 1e-4) })
	}
	t.Run("recip", func(t *testing.T) { parity1(t, "recip", anz, ops.Recip, 1e-5) })
	pos := make([]float32, n)
	for i, v := range randF32(n, 72) {
		pos[i] = float32(math.Abs(float64(v))) * 3
	}
	ap := mustNew(t, pos, []int{7, 111}, cpu)
	t.Run("powf_frac", func(t *testing.T) {
		parity1(t, "powf", ap, func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.PowScalar(x, 1.7) }, 1e-4)
	})
}

func TestBatch1BinaryParity(t *testing.T) {
	cpu := device.CPU()
	a := mustNew(t, randF32(6*40, 73), []int{6, 40}, cpu)
	b := mustNew(t, randF32(6*40, 74), []int{6, 40}, cpu)
	row := mustNew(t, randF32(40, 75), []int{40}, cpu)
	for name, fn := range map[string]func(a, b *tensor.Tensor) (*tensor.Tensor, error){"maximum": ops.Maximum, "minimum": ops.Minimum} {
		t.Run(name, func(t *testing.T) { parity2(t, name, a, b, fn, 0) })
		t.Run(name+"_broadcast", func(t *testing.T) { parity2(t, name, a, row, fn, 0) })
	}
}

func TestBatch1LayoutParity(t *testing.T) {
	cpu := device.CPU()
	x := mustNew(t, randF32(3*5*7, 76), []int{3, 5, 7}, cpu)
	xt, err := x.Transpose(1, 2)
	if err != nil {
		t.Fatal(err)
	}
	for _, src := range []*tensor.Tensor{x, xt} {
		for _, dims := range [][]int{{0}, {-1}, {0, 2}, {0, 1, 2}} {
			parity1(t, "flip", src, func(v *tensor.Tensor) (*tensor.Tensor, error) { return ops.Flip(v, dims...) }, 0)
		}
		for _, c := range [][2]int{{2, 0}, {-3, 1}, {9, 2}, {0, -1}} {
			parity1(t, "roll", src, func(v *tensor.Tensor) (*tensor.Tensor, error) { return ops.Roll(v, c[0], c[1]) }, 0)
		}
		for _, k := range []int{-2, 0, 1, 4} {
			parity1(t, "tril", src, func(v *tensor.Tensor) (*tensor.Tensor, error) { return tensor.Tril(v, k) }, 0)
			parity1(t, "triu", src, func(v *tensor.Tensor) (*tensor.Tensor, error) { return tensor.Triu(v, k) }, 0)
		}
	}
}

// Dropout's mask comes from a different random stream on each backend:
// check the kept values are x / (1-p) and the dropped share is about p.
func TestBatch1Dropout(t *testing.T) {
	gpu := gpuOrSkip(t)
	n := 1 << 16
	vals := make([]float32, n)
	for i := range vals {
		vals[i] = 1 + float32(i%7)
	}
	x := mustNew(t, vals, []int{n}, device.CPU())
	xg, err := x.To(gpu)
	if err != nil {
		t.Fatal(err)
	}
	const p = 0.3
	y, err := ops.Dropout(xg, p, true)
	if err != nil {
		t.Fatal(err)
	}
	if y.Device().Kind() != device.KindWebGPU {
		t.Fatalf("dropout ran on %v", y.Device())
	}
	got := toCPUF32(t, y)
	zero := 0
	for i, v := range got {
		if v == 0 {
			zero++
			continue
		}
		if want := vals[i] / (1 - p); math.Abs(float64(v-want)) > 1e-5*float64(want) {
			t.Fatalf("kept [%d] = %v, want %v", i, v, want)
		}
	}
	if frac := float64(zero) / float64(n); math.Abs(frac-p) > 0.01 {
		t.Errorf("dropped %.4f, want about %v", frac, p)
	}
	y2, err := ops.Dropout(xg, p, true)
	if err != nil {
		t.Fatal(err)
	}
	same := 0
	for i, v := range toCPUF32(t, y2) {
		if (v == 0) == (got[i] == 0) {
			same++
		}
	}
	if same == n {
		t.Error("two calls gave the same mask")
	}
}

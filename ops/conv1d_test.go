package ops_test

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

func TestConv1dIdentity(t *testing.T) {
	// 1×1 kernel passes input through. input: (1, 1, 5), weight: (1, 1, 1) = [1].
	in, _ := tensor.New([]float32{1, 2, 3, 4, 5}, []int{1, 1, 5}, device.CPU())
	w, _ := tensor.New([]float32{1}, []int{1, 1, 1}, device.CPU())
	out, err := ops.Conv1d(in, w, nil, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tensor.MustSlice[float32](out), []float32{1, 2, 3, 4, 5}) {
		t.Errorf("got %v", tensor.MustSlice[float32](out))
	}
}

func TestConv1dSum3(t *testing.T) {
	// Kernel of size 3 all-ones on input [1..5] with stride=1, padding=0 → output
	// length = (5 - 3)/1 + 1 = 3. Values: [1+2+3, 2+3+4, 3+4+5] = [6, 9, 12].
	in, _ := tensor.New([]float32{1, 2, 3, 4, 5}, []int{1, 1, 5}, device.CPU())
	w, _ := tensor.Ones(dtype.F32, []int{1, 1, 3}, device.CPU())
	out, _ := ops.Conv1d(in, w, nil, 1, 0)
	if !slices.Equal(tensor.MustSlice[float32](out), []float32{6, 9, 12}) {
		t.Errorf("got %v", tensor.MustSlice[float32](out))
	}
}

func TestConv1dErrors(t *testing.T) {
	// Wrong rank
	in, _ := tensor.Zeros(dtype.F32, []int{1, 3}, device.CPU())
	w, _ := tensor.Zeros(dtype.F32, []int{1, 1, 1}, device.CPU())
	if _, err := ops.Conv1d(in, w, nil, 1, 0); err == nil {
		t.Error("expected rank error")
	}
	// Cin mismatch
	in3, _ := tensor.Zeros(dtype.F32, []int{1, 2, 5}, device.CPU())
	wBad, _ := tensor.Zeros(dtype.F32, []int{1, 5, 3}, device.CPU())
	if _, err := ops.Conv1d(in3, wBad, nil, 1, 0); err == nil {
		t.Error("expected Cin mismatch")
	}
}

func TestUpsampleNearest(t *testing.T) {
	// (1, 1, 2, 2) input scaled by (2, 2) → (1, 1, 4, 4).
	in, _ := tensor.New([]float32{1, 2, 3, 4}, []int{1, 1, 2, 2}, device.CPU())
	out, err := ops.UpsampleNearest(in, [2]int{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	if out.Dim(2) != 4 || out.Dim(3) != 4 {
		t.Errorf("shape = %v", out.Shape())
	}
	// Each input value should be replicated 2x2 times.
	want := []float32{
		1, 1, 2, 2,
		1, 1, 2, 2,
		3, 3, 4, 4,
		3, 3, 4, 4,
	}
	if !slices.Equal(tensor.MustSlice[float32](out), want) {
		t.Errorf("got %v, want %v", tensor.MustSlice[float32](out), want)
	}
}

// TestConv1dLargeMatchesDirect checks the CPU kernel's unfold + matmul path
// (taken when Cout·Lout·Cin·k ≥ 65536) against a direct loop, with batch,
// stride, padding and bias.
func TestConv1dLargeMatchesDirect(t *testing.T) {
	const N, Cin, L, Cout, K, stride, pad = 2, 12, 301, 20, 7, 3, 4
	rng := rand.New(rand.NewSource(1))
	gen := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	x, w, b := gen(N*Cin*L), gen(Cout*Cin*K), gen(Cout)
	xt, _ := tensor.New(x, []int{N, Cin, L}, device.CPU())
	wt, _ := tensor.New(w, []int{Cout, Cin, K}, device.CPU())
	bt, _ := tensor.New(b, []int{Cout}, device.CPU())
	out, err := ops.Conv1d(xt, wt, bt, stride, pad)
	if err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](out)
	Lout := (L+2*pad-K)/stride + 1
	if Cout*Lout*Cin*K < 1<<16 {
		t.Fatalf("case too small for the matmul path")
	}
	worst := 0.0
	for n := range N {
		for co := range Cout {
			for o := range Lout {
				acc := float64(b[co])
				for ci := range Cin {
					for k := range K {
						if p := o*stride - pad + k; p >= 0 && p < L {
							acc += float64(x[n*Cin*L+ci*L+p]) * float64(w[co*Cin*K+ci*K+k])
						}
					}
				}
				worst = max(worst, math.Abs(acc-float64(got[n*Cout*Lout+co*Lout+o])))
			}
		}
	}
	if worst > 1e-4 {
		t.Fatalf("max |diff| %.2e", worst)
	}
}

// Conv1dPad gives the bits of Pad then an unpadded Conv1d (the direct loop
// and the matmul path, strided, 1x1), and ConvTranspose1dCrop those of the
// full ConvTranspose1d narrowed.
func TestConv1dPadAndConvTransposeCrop(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	mk := func(dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		x, _ := tensor.New(v, dims, device.CPU())
		return x
	}
	same := func(name string, a, b *tensor.Tensor) {
		t.Helper()
		if !slices.Equal(a.Shape().Dims(), b.Shape().Dims()) || !slices.Equal(tensor.MustSlice[float32](a), tensor.MustSlice[float32](b)) {
			t.Errorf("%s: %v vs %v, or values differ", name, a.Shape(), b.Shape())
		}
	}
	for _, c := range []struct{ Cin, L, Cout, k, s, left, right int }{
		{3, 9, 2, 3, 1, 2, 0}, {64, 300, 32, 7, 1, 6, 0}, {32, 120, 64, 8, 4, 4, 2}, {48, 200, 48, 1, 1, 0, 0}, {16, 50, 24, 3, 2, 0, 3},
	} {
		x, w, b := mk(1, c.Cin, c.L), mk(c.Cout, c.Cin, c.k), mk(c.Cout)
		got, err := ops.Conv1dPad(x, w, b, c.s, c.left, c.right)
		if err != nil {
			t.Fatal(err)
		}
		p, _ := ops.Pad(x, 2, c.left, c.right)
		want, err := ops.Conv1d(p, w, b, c.s, 0)
		if err != nil {
			t.Fatal(err)
		}
		same("Conv1dPad", got, want)
	}
	for _, c := range []struct{ Cin, L, CoutG, k, s, groups int }{{64, 40, 32, 16, 8, 1}, {16, 30, 1, 4, 2, 16}, {12, 21, 3, 6, 3, 2}} {
		x, w, b := mk(1, c.Cin, c.L), mk(c.Cin, c.CoutG, c.k), mk(c.CoutG*c.groups)
		crop := c.k - c.s
		got, err := ops.ConvTranspose1dCrop(x, w, b, c.s, c.groups, crop)
		if err != nil {
			t.Fatal(err)
		}
		y, err := ops.ConvTranspose1d(x, w, b, c.s, 0, 0, 1, c.groups)
		if err != nil {
			t.Fatal(err)
		}
		y, _ = y.Narrow(2, 0, y.Dim(2)-crop)
		y, _ = y.Contiguous()
		same("ConvTranspose1dCrop", got, y)
	}
}

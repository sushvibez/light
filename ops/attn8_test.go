package ops_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// attn8Case is one FlashAttention8 input: (B, S, H, 128) BF16 q, k, v of
// standard normals, q times qMul (sharper softmax rows), k plus kBias in
// every channel (the offset k's smoothing removes).
type attn8Case struct {
	B, S, H     int
	qMul, kBias float64
}

var attn8Cases = []attn8Case{{1, 64, 2, 1, 0}, {1, 200, 3, 1, 0}, {2, 333, 2, 1, 3}, {1, 1031, 2, 3, 0}, {1, 1, 1, 1, 0}, {1, 700, 2, 2, 1}}

func (c attn8Case) String() string {
	return fmt.Sprintf("B=%d S=%d H=%d q*%g k+%g", c.B, c.S, c.H, c.qMul, c.kBias)
}

// attn8Inputs are the case's q, k, v on the CPU and their BF16 values.
func attn8Inputs(t *testing.T, c attn8Case) (x [3]*tensor.Tensor, vals [3][]float32) {
	t.Helper()
	rng := rand.New(rand.NewPCG(uint64(c.S), uint64(c.H)))
	n := c.B * c.S * c.H * 128
	for i := range x {
		d := make([]float32, n)
		for j := range d {
			r := rng.NormFloat64()
			switch i {
			case 0:
				r *= c.qMul
			case 1:
				r += c.kBias
			}
			d[j] = float32(r)
		}
		f, err := tensor.New(d, []int{c.B, c.S, c.H, 128}, device.CPU())
		if err == nil {
			x[i], err = ops.Cast(f, dtype.BF16)
		}
		if err != nil {
			t.Fatal(err)
		}
		vals[i] = f32(t, x[i])
	}
	return x, vals
}

// attn8Exact is softmax(q·kᵀ/√128)·v in F64 on the BF16 values and the same
// with the probabilities rounded to BF16 before P·V (what the 16-bit flash
// attention kernels do), both (B, S, H, 128).
func attn8Exact(c attn8Case, vals [3][]float32) (exact, bf16P []float64) {
	q, k, v := vals[0], vals[1], vals[2]
	exact, bf16P = make([]float64, len(q)), make([]float64, len(q))
	idx := func(b, s, h int) int { return ((b*c.S+s)*c.H + h) * 128 }
	sc, p := make([]float64, c.S), make([]float64, c.S)
	for b := range c.B {
		for h := range c.H {
			for i := range c.S {
				m := math.Inf(-1)
				for j := range c.S {
					d := 0.0
					for e := range 128 {
						d += float64(q[idx(b, i, h)+e]) * float64(k[idx(b, j, h)+e])
					}
					sc[j] = d / math.Sqrt(128)
					m = math.Max(m, sc[j])
				}
				l := 0.0
				for j := range c.S {
					sc[j] = math.Exp(sc[j] - m)
					p[j] = float64(dtype.BF16FromF32(float32(sc[j])).ToF32())
					l += sc[j]
				}
				for e := range 128 {
					o, ob := 0.0, 0.0
					for j := range c.S {
						o += sc[j] * float64(v[idx(b, j, h)+e])
						ob += p[j] * float64(v[idx(b, j, h)+e])
					}
					exact[idx(b, i, h)+e], bf16P[idx(b, i, h)+e] = o/l, ob/l
				}
			}
		}
	}
	return exact, bf16P
}

func relL2(got []float32, want []float64) float64 {
	d, n := 0.0, 0.0
	for i, w := range want {
		d += math.Pow(float64(got[i])-w, 2)
		n += w * w
	}
	return math.Sqrt(d / n)
}

func relL2f(got, want []float64) float64 {
	g := make([]float32, len(got))
	for i, v := range got {
		g[i] = float32(v)
	}
	return relL2(g, want)
}

// attn8Run is FlashAttention8SeqMajorInPlace on x moved to dev (a copy on
// a GPU, which rewrites it; the CPU reference leaves its inputs), F32 out.
func attn8Run(t *testing.T, x [3]*tensor.Tensor, dev device.Device, pv ops.Attn8PV) []float32 {
	t.Helper()
	var in [3]*tensor.Tensor
	for i := range x {
		c, err := x[i].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		in[i] = c
	}
	out, err := tensor.Empty(dtype.F32, x[0].Shape().Dims(), dev)
	if err != nil {
		t.Fatal(err)
	}
	ws, err := ops.NewAttn8Scratch(in[0])
	if err != nil {
		t.Fatal(err)
	}
	if err := ops.FlashAttention8SeqMajorInPlace(out, in[0], in[1], in[2], ws, pv); err != nil {
		t.Fatal(err)
	}
	return f32(t, out)
}

// The CPU arithmetic of FlashAttention8 (kernels/cpu/attn8.go, the GPU's
// reference) against exact attention: INT8 q·kᵀ with F16 or E4M3 P·V stays
// within a few times the error of rounding P to BF16, which the 16-bit
// kernels do; k's offset, which the smoothing removes, costs nothing.
func TestFlashAttention8CPUReference(t *testing.T) {
	for _, c := range attn8Cases {
		x, vals := attn8Inputs(t, c)
		exact, bf16P := attn8Exact(c, vals)
		e16 := relL2f(bf16P, exact)
		for _, pv := range []ops.Attn8PV{ops.Attn8F16, ops.Attn8FP8} {
			got := attn8Run(t, x, device.CPU(), pv)
			r := relL2(got, exact)
			t.Logf("%v %v: relative L2 %.3g from exact (BF16 P: %.3g)", c, pv, r, e16)
			if r > attn8CPUBar[pv] {
				t.Errorf("%v %v: relative L2 %.3g from exact attention, at most %g", c, pv, r, attn8CPUBar[pv])
			}
		}
	}
}

// attn8CPUBar bounds the CPU reference's relative L2 error from exact
// attention on attn8Cases.
var attn8CPUBar = map[ops.Attn8PV]float64{ops.Attn8F16: 0.02, ops.Attn8FP8: 0.04}

// FlashAttention8's argument checks.
func TestFlashAttention8Rejects(t *testing.T) {
	q, err := tensor.Zeros(dtype.BF16, []int{1, 8, 2, 64}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out, _ := tensor.Zeros(dtype.F32, []int{1, 8, 2, 64}, device.CPU())
	if ops.FlashAttention8SeqMajorInPlace(out, q, q, q, nil, ops.Attn8Auto) == nil {
		t.Error("head dim 64 accepted")
	}
	q, _ = tensor.Zeros(dtype.BF16, []int{1, 8, 2, 128}, device.CPU())
	out, _ = tensor.Zeros(dtype.F32, []int{1, 8, 2, 128}, device.CPU())
	small, _ := tensor.Zeros(dtype.F32, []int{16}, device.CPU())
	if ops.FlashAttention8SeqMajorInPlace(out, q, q, q, small, ops.Attn8Auto) == nil {
		t.Error("a short scratch accepted")
	}
	ws, err := ops.NewAttn8Scratch(q)
	if err != nil {
		t.Fatal(err)
	}
	if err := ops.FlashAttention8SeqMajorInPlace(out, q, q, q, ws, ops.Attn8Auto); err != nil {
		t.Errorf("valid operands: %v", err)
	}
	if !ops.FlashAttention8On(device.CPU()) {
		t.Error("no CPU reference registered")
	}
}

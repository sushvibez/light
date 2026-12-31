//go:build !nocuda && cgo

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

// FlashAttentionBF16 against an F64 softmax(q·kᵀ/√D)·v on the same
// BF16-rounded inputs: lengths off the 64 / 128 tiles, causal or not. The
// kernel rounds the probabilities to BF16 for the P·V product, so it is
// held to BF16-level error relative to the output's scale.
func TestFlashAttentionBF16MatchesReference(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(7, 8))
	for _, c := range []struct {
		B, NH, S, D int
		causal      bool
	}{{1, 2, 64, 128, false}, {2, 3, 200, 128, false}, {1, 2, 333, 128, true}, {1, 1, 1, 128, false}, {1, 4, 1031, 128, false},
		{1, 2, 64, 64, false}, {2, 3, 200, 64, false}, {1, 2, 333, 64, true}, {1, 4, 1031, 64, false},
		{1, 2, 1, 256, true}, {1, 2, 31, 256, true}, {1, 2, 128, 256, true}, {2, 3, 333, 256, true}, {1, 4, 1031, 256, true}, {2, 3, 200, 256, false}} {
		D := c.D
		n := c.B * c.NH * c.S * D
		mk := func(scale float32) ([]float64, *tensor.Tensor) {
			x := randTensor(t, rng, []int{c.B, c.NH, c.S, D}, scale, device.CPU(), dtype.BF16)
			ref := f32(t, x) // the BF16 values, exactly
			r := make([]float64, n)
			for i, v := range ref {
				r[i] = float64(v)
			}
			g, err := x.To(gpu)
			if err != nil {
				t.Fatal(err)
			}
			return r, g
		}
		qr, q := mk(2) // scores spread wide enough to exercise the running max
		kr, k := mk(1)
		vr, v := mk(1)
		out, err := ops.FlashAttentionBF16(q, k, v, c.causal)
		skipIfNeedsAmpere(t, gpu, err)
		if err != nil {
			t.Fatal(err)
		}
		got := f32(t, out)
		scale := 1 / math.Sqrt(float64(D))
		maxErr, maxRef := 0.0, 0.0
		for bh := 0; bh < c.B*c.NH; bh++ {
			base := bh * c.S * D
			for i := 0; i < c.S; i++ {
				jEnd := c.S
				if c.causal {
					jEnd = i + 1
				}
				s := make([]float64, jEnd)
				m := math.Inf(-1)
				for j := range jEnd {
					dot := 0.0
					for d := range D {
						dot += qr[base+i*D+d] * kr[base+j*D+d]
					}
					s[j] = dot * scale
					m = math.Max(m, s[j])
				}
				l := 0.0
				for j := range s {
					s[j] = math.Exp(s[j] - m)
					l += s[j]
				}
				for d := range D {
					o := 0.0
					for j := range s {
						o += s[j] * vr[base+j*D+d]
					}
					o /= l
					maxRef = math.Max(maxRef, math.Abs(o))
					maxErr = math.Max(maxErr, math.Abs(o-float64(got[base+i*D+d])))
				}
			}
		}
		t.Logf("B=%d NH=%d S=%d D=%d causal=%v: max |err| %.3g (max |out| %.3g)", c.B, c.NH, c.S, D, c.causal, maxErr, maxRef)
		if maxErr > 1e-2*math.Max(maxRef, 1e-3) {
			t.Errorf("S=%d causal=%v: max error %.3g", c.S, c.causal, maxErr)
		}
	}
}

// BenchmarkFlashAttentionBF16 is one Z-Image 1024² attention: 30 heads over
// 4160 tokens (and the F32 kernel it replaces, for comparison).
func BenchmarkFlashAttentionBF16(b *testing.B) {
	gpu := gpuOrSkip(b)
	rng := rand.New(rand.NewPCG(1, 1))
	dims := []int{1, 30, 4160, 128}
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F32} {
		var x [3]*tensor.Tensor
		for i := range x {
			c := randTensorB(b, rng, dims, dt)
			g, err := c.To(gpu)
			if err != nil {
				b.Fatal(err)
			}
			x[i] = g
		}
		b.Run(dt.String(), func(b *testing.B) {
			for b.Loop() {
				var o *tensor.Tensor
				var err error
				if dt == dtype.BF16 {
					o, err = ops.FlashAttentionBF16(x[0], x[1], x[2], false)
				} else {
					o, err = ops.FlashAttention(x[0], x[1], x[2], false)
				}
				if err != nil {
					b.Fatal(err)
				}
				syncGPU(b, o)
			}
			flops := 4.0 * 30 * 4160 * 4160 * 128
			b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e12, "TFLOPS")
		})
	}
}

// BenchmarkFlashAttentionBF16Causal is a prompt's attention at each head dim:
// 8 heads over 16,384 tokens, half of the products masked.
func BenchmarkFlashAttentionBF16Causal(b *testing.B) {
	gpu := gpuOrSkip(b)
	rng := rand.New(rand.NewPCG(1, 1))
	const H, S = 8, 16384
	for _, D := range []int{64, 128, 256} {
		var x [3]*tensor.Tensor
		for i := range x {
			g, err := randTensorB(b, rng, []int{1, H, S, D}, dtype.BF16).To(gpu)
			if err != nil {
				b.Fatal(err)
			}
			x[i] = g
		}
		b.Run(fmt.Sprintf("D%d", D), func(b *testing.B) {
			for b.Loop() {
				o, err := ops.FlashAttentionBF16(x[0], x[1], x[2], true)
				if err != nil {
					b.Fatal(err)
				}
				syncGPU(b, o)
			}
			b.ReportMetric(2*H*S*S*float64(D)*float64(b.N)/b.Elapsed().Seconds()/1e12, "TFLOPS")
		})
	}
}

func randTensorB(b *testing.B, rng *rand.Rand, dims []int, dt dtype.DType) *tensor.Tensor {
	n := 1
	for _, d := range dims {
		n *= d
	}
	data := make([]float32, n)
	for i := range data {
		data[i] = float32(rng.NormFloat64())
	}
	x, err := tensor.New(data, dims, device.CPU())
	if err != nil {
		b.Fatal(err)
	}
	if dt != dtype.F32 {
		if x, err = ops.Cast(x, dt); err != nil {
			b.Fatal(err)
		}
	}
	return x
}

// syncGPU waits for x by reading one element of it back.
func syncGPU(b *testing.B, x *tensor.Tensor) {
	one := x
	for d := range x.Rank() {
		var err error
		if one, err = one.Narrow(d, 0, 1); err != nil {
			b.Fatal(err)
		}
	}
	if _, err := one.To(device.CPU()); err != nil {
		b.Fatal(err)
	}
}

// The (B, S, NH, D) entry point computes exactly what the head-major one
// does on the permuted operands (same blocks, same arithmetic).
func TestFlashAttentionBF16SeqMajorMatchesHeadMajor(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(9, 10))
	for _, D := range []int{128, 256} {
		testSeqMajorMatchesHeadMajor(t, gpu, rng, D)
	}
}

func testSeqMajorMatchesHeadMajor(t *testing.T, gpu device.Device, rng *rand.Rand, D int) {
	t.Helper()
	B, S, NH := 2, 177, 3
	var sm, hm [3]*tensor.Tensor
	for i := range sm {
		x := randTensor(t, rng, []int{B, S, NH, D}, 1.5, device.CPU(), dtype.BF16)
		g, err := x.To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		sm[i] = g
		if hm[i], err = g.Permute(0, 2, 1, 3); err != nil {
			t.Fatal(err)
		}
	}
	for _, causal := range []bool{false, true} {
		a, err := ops.FlashAttentionBF16SeqMajor(sm[0], sm[1], sm[2], causal)
		if err != nil {
			t.Fatal(err)
		}
		b, err := ops.FlashAttentionBF16(hm[0], hm[1], hm[2], causal)
		if err != nil {
			t.Fatal(err)
		}
		if b, err = b.Permute(0, 2, 1, 3); err != nil {
			t.Fatal(err)
		}
		got, want := f32(t, a), f32(t, b)
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("D=%d causal=%v: element %d: %g, head-major %g", D, causal, i, got[i], want[i])
			}
		}
	}
}

// Unmasked attention with more or fewer key rows than query rows (Qwen-Image
// 2.1's cached prefix), against an F64 reference on the same BF16 inputs.
func TestFlashAttentionBF16CrossMatchesReference(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(11, 12))
	for _, c := range []struct{ B, S, Sk, NH, D int }{{1, 24, 103, 2, 64}, {1, 24, 103, 2, 128}, {2, 130, 333, 3, 128}, {1, 333, 70, 2, 128}, {1, 200, 1031, 2, 64}, {1, 200, 333, 2, 256}} {
		mk := func(S int, scale float32) ([]float32, *tensor.Tensor) {
			x := randTensor(t, rng, []int{c.B, S, c.NH, c.D}, scale, device.CPU(), dtype.BF16)
			g, err := x.To(gpu)
			if err != nil {
				t.Fatal(err)
			}
			return f32(t, x), g
		}
		qr, q := mk(c.S, 2)
		kr, k := mk(c.Sk, 1)
		vr, v := mk(c.Sk, 1)
		if !ops.FlashAttentionBF16CrossOK(q, k, v) {
			t.Fatalf("%+v: not taken", c)
		}
		if _, err := ops.FlashAttentionBF16SeqMajor(q, k, v, true); err == nil {
			t.Fatalf("%+v: a causal mask was accepted", c)
		}
		out, err := ops.FlashAttentionBF16SeqMajor(q, k, v, false)
		if err != nil {
			t.Fatal(err)
		}
		got := f32(t, out)
		maxErr, maxRef := 0.0, 0.0
		at := func(x []float32, b, s, h, d int) float64 { return float64(x[((b*len(x)/c.B/c.NH/c.D+s)*c.NH+h)*c.D+d]) }
		p := make([]float64, c.Sk)
		for b := range c.B {
			for h := range c.NH {
				for i := range c.S {
					top, sum := math.Inf(-1), 0.0
					for j := range p {
						p[j] = 0
						for d := range c.D {
							p[j] += at(qr, b, i, h, d) * at(kr, b, j, h, d)
						}
						p[j] /= math.Sqrt(float64(c.D))
						top = math.Max(top, p[j])
					}
					for j := range p {
						p[j] = math.Exp(p[j] - top)
						sum += p[j]
					}
					for d := range c.D {
						w := 0.0
						for j := range p {
							w += p[j] / sum * at(vr, b, j, h, d)
						}
						maxErr = math.Max(maxErr, math.Abs(w-at(got, b, i, h, d)))
						maxRef = math.Max(maxRef, math.Abs(w))
					}
				}
			}
		}
		t.Logf("%+v: max error %.3g of %.3g", c, maxErr, maxRef)
		if maxErr > 0.01*maxRef {
			t.Errorf("%+v: max error %.3g of %.3g", c, maxErr, maxRef)
		}
	}
}

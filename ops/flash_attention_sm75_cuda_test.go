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

// The 16-bit flash attention's CUDA-core kernels (flash_attn_sm75.cu, what
// GPUs below compute capability 8.0 run; LIGHT_FLASH_SM75=1 forces them on any
// GPU) against the F32 FlashAttention on the same 16-bit-rounded inputs, held
// to the tensor-core kernels' bar: max error within 1 % of the output's
// largest magnitude. Head-major and (B, S, NH, D) layouts, causal or not,
// lengths off the tiles, BF16 and F16, more keys than queries (cross
// attention) and cached keys before the queries (prior).
func TestFlashAttentionSM75MatchesF32(t *testing.T) {
	gpu := gpuOrSkip(t)
	t.Setenv("LIGHT_FLASH_SM75", "1")
	rng := rand.New(rand.NewPCG(21, 22))
	type tc struct {
		B, NH, S, Sk, D int
		dt              dtype.DType
		causal, seqMaj  bool
		prior           bool // Sk - S keys cached before the queries (causal)
	}
	var cases []tc
	for _, D := range []int{64, 128, 256} {
		cases = append(cases,
			tc{1, 2, 1, 1, D, dtype.BF16, false, false, false},
			tc{2, 3, 200, 200, D, dtype.BF16, false, false, false},
			tc{1, 2, 333, 333, D, dtype.BF16, true, false, false},
			tc{2, 3, 177, 177, D, dtype.BF16, true, true, false},
			tc{1, 2, 24, 103, D, dtype.BF16, false, true, false},
			tc{2, 2, 130, 333, D, dtype.BF16, false, true, false})
	}
	// F16 has the (B, S, NH, 64) entry only.
	cases = append(cases, tc{1, 2, 1, 1, 64, dtype.F16, false, true, false}, tc{2, 3, 200, 200, 64, dtype.F16, false, true, false},
		tc{2, 3, 177, 177, 64, dtype.F16, true, true, false}, tc{1, 2, 24, 103, 64, dtype.F16, false, true, false},
		tc{2, 2, 130, 333, 64, dtype.F16, false, true, false},
		tc{1, 4, 1031, 1031, 128, dtype.BF16, false, false, false},
		tc{1, 2, 70, 333, 128, dtype.BF16, true, false, true}, tc{2, 3, 1, 129, 128, dtype.BF16, true, false, true})
	for _, c := range cases {
		name := fmt.Sprintf("%v/D%d/S%d/Sk%d/causal=%v/seqmajor=%v/prior=%v", c.dt, c.D, c.S, c.Sk, c.causal, c.seqMaj, c.prior)
		// Head-major (B, NH, rows, D) inputs, 16-bit on the GPU (as (B,
		// rows, NH, D) for the seq-major entries), and their exact F32 values.
		mk := func(rows int, scale float32) (*tensor.Tensor, *tensor.Tensor) {
			x := randTensor(t, rng, []int{c.B, c.NH, rows, c.D}, scale, device.CPU(), c.dt)
			f, err := ops.Cast(x, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			if c.seqMaj {
				if x, err = x.Permute(0, 2, 1, 3); err != nil {
					t.Fatal(err)
				}
				if x, err = x.Contiguous(); err != nil {
					t.Fatal(err)
				}
			}
			g, err := x.To(gpu)
			if err != nil {
				t.Fatal(err)
			}
			return g, f
		}
		q, qf := mk(c.S, 2) // scores spread wide enough to exercise the running max
		k, kf := mk(c.Sk, 1)
		v, vf := mk(c.Sk, 1)

		var out *tensor.Tensor
		var err error
		switch {
		case c.prior:
			out, err = ops.FlashAttentionBF16Prior(q, k, v)
		case c.dt == dtype.F16:
			out, err = ops.FlashAttentionF16SeqMajor(q, k, v, c.causal)
		case c.seqMaj:
			out, err = ops.FlashAttentionBF16SeqMajor(q, k, v, c.causal)
		default:
			out, err = ops.FlashAttentionBF16(q, k, v, c.causal)
		}
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if out, err = out.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		if c.seqMaj {
			if out, err = out.Permute(0, 2, 1, 3); err != nil {
				t.Fatal(err)
			}
			if out, err = out.Contiguous(); err != nil {
				t.Fatal(err)
			}
		}
		got := f32(t, out)

		// The F32 reference runs self-attention: with cached keys, the full
		// causal attention's last S rows; with more keys than queries (no
		// mask), queries padded with zero rows to Sk, then its first S rows.
		qr := qf
		first := 0
		if c.Sk != c.S {
			pad, err := tensor.Zeros(dtype.F32, []int{c.B, c.NH, c.Sk - c.S, c.D}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			if c.prior {
				qr, err = ops.Concat([]*tensor.Tensor{pad, qf}, 2)
				first = c.Sk - c.S
			} else {
				qr, err = ops.Concat([]*tensor.Tensor{qf, pad}, 2)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		var in [3]*tensor.Tensor
		for i, x := range []*tensor.Tensor{qr, kf, vf} {
			if in[i], err = x.To(gpu); err != nil {
				t.Fatal(err)
			}
		}
		ref, err := ops.FlashAttention(in[0], in[1], in[2], c.causal)
		if err != nil {
			t.Fatal(err)
		}
		if ref, err = ref.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		if ref, err = ref.Narrow(2, first, c.S); err != nil {
			t.Fatal(err)
		}
		if ref, err = ref.Contiguous(); err != nil {
			t.Fatal(err)
		}
		want := f32(t, ref)
		maxErr, maxRef := 0.0, 0.0
		for i := range want {
			maxRef = math.Max(maxRef, math.Abs(float64(want[i])))
			maxErr = math.Max(maxErr, math.Abs(float64(got[i])-float64(want[i])))
		}
		t.Logf("%s: max |err| %.3g (max |out| %.3g)", name, maxErr, maxRef)
		if !(maxErr <= 1e-2*math.Max(maxRef, 1e-3)) {
			t.Errorf("%s: max error %.3g of %.3g", name, maxErr, maxRef)
		}
	}
}

// BenchmarkFlashAttentionSM75 is BenchmarkFlashAttentionBF16's Z-Image 1024²
// attention (30 heads over 4160 tokens, head dim 128) and a head dim 64 one
// on the CUDA-core 16-bit kernels, with the F32 FlashAttention of the same
// shapes to compare.
func BenchmarkFlashAttentionSM75(b *testing.B) {
	gpu := gpuOrSkip(b)
	b.Setenv("LIGHT_FLASH_SM75", "1")
	rng := rand.New(rand.NewPCG(1, 1))
	for _, D := range []int{64, 128} {
		dims := []int{1, 30, 4160, D}
		for _, dt := range []dtype.DType{dtype.BF16, dtype.F16, dtype.F32} {
			if dt == dtype.F16 && D != 64 {
				continue // the (B, S, NH, 64) entry only
			}
			var x [3]*tensor.Tensor
			for i := range x {
				d := dims
				if dt == dtype.F16 {
					d = []int{1, 4160, 30, D} // (B, S, NH, D)
				}
				g, err := randTensorB(b, rng, d, dt).To(gpu)
				if err != nil {
					b.Fatal(err)
				}
				x[i] = g
			}
			b.Run(fmt.Sprintf("D%d/%v", D, dt), func(b *testing.B) {
				for b.Loop() {
					var o *tensor.Tensor
					var err error
					switch dt {
					case dtype.BF16:
						o, err = ops.FlashAttentionBF16(x[0], x[1], x[2], false)
					case dtype.F16:
						o, err = ops.FlashAttentionF16SeqMajor(x[0], x[1], x[2], false)
					default:
						o, err = ops.FlashAttention(x[0], x[1], x[2], false)
					}
					if err != nil {
						b.Fatal(err)
					}
					syncGPU(b, o)
				}
				flops := 4.0 * 30 * 4160 * 4160 * float64(D)
				b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e12, "TFLOPS")
			})
		}
	}
}

//go:build darwin && arm64 && !nometal

package metal_test

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Parity of the second set of 16-bit kernels (attn16.go, conv16b.go,
// index.go, castx.go): 16-bit flash attention against a float64
// reference on the widened inputs; conv1d / conv2d / GroupNorm against
// the F32 CPU op on the widened inputs, rounded once (the CPU has no
// 16-bit kernel for them); the index ops and the casts bit for bit
// against the CPU's own kernels. Each Metal call must run without any CPU
// fallback.

// attnRef is softmax(q·kᵀ·scale)·v in float64 per (b, h, query i), over
// q (B, S, H, D) and k, v (B, Sk, H, D) when seqMajor, else q (B·H, S, D)
// and k, v (B·H, Sk, D); causal: query i sees keys up to prior + i.
func attnRef(q, k, v []float32, B, H, S, Sk, D int, seqMajor, causal bool, prior int) []float32 {
	out := make([]float32, len(q))
	scale := 1 / math.Sqrt(float64(D))
	qi := func(b, h, i, d int) int {
		if seqMajor {
			return ((b*S+i)*H+h)*D + d
		}
		return ((b*H+h)*S+i)*D + d
	}
	ki := func(b, h, j, d int) int {
		if seqMajor {
			return ((b*Sk+j)*H+h)*D + d
		}
		return ((b*H+h)*Sk+j)*D + d
	}
	for b := range B {
		for h := range H {
			for i := range S {
				jm := Sk
				if causal {
					jm = min(prior+i+1, Sk)
				}
				s := make([]float64, jm)
				mx := math.Inf(-1)
				for j := range jm {
					var dot float64
					for d := range D {
						dot += float64(q[qi(b, h, i, d)]) * float64(k[ki(b, h, j, d)])
					}
					s[j] = dot * scale
					mx = math.Max(mx, s[j])
				}
				var den float64
				for j := range s {
					s[j] = math.Exp(s[j] - mx)
					den += s[j]
				}
				for d := range D {
					var a float64
					for j := range s {
						a += s[j] * float64(v[ki(b, h, j, d)])
					}
					out[qi(b, h, i, d)] = float32(a / den)
				}
			}
		}
	}
	return out
}

func TestHalfFlashAttnParity(t *testing.T) {
	g := metalOrSkip(t)
	type attnFn func(q, k, v *tensor.Tensor) (*tensor.Tensor, error)
	for _, c := range []struct {
		name        string
		dt          dtype.DType
		B, H, S, Sk int
		D           int
		seqMajor    bool
		causal      bool
		prior       int
		fn          attnFn
	}{
		{"bf16 head-major", dtype.BF16, 2, 3, 37, 37, 64, false, false, 0,
			func(q, k, v *tensor.Tensor) (*tensor.Tensor, error) { return ops.FlashAttentionBF16(q, k, v, false) }},
		{"bf16 head-major causal", dtype.BF16, 1, 2, 70, 70, 128, false, true, 0,
			func(q, k, v *tensor.Tensor) (*tensor.Tensor, error) { return ops.FlashAttentionBF16(q, k, v, true) }},
		{"bf16 seq-major causal", dtype.BF16, 2, 2, 33, 33, 64, true, true, 0,
			func(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
				return ops.FlashAttentionBF16SeqMajor(q, k, v, true)
			}},
		{"bf16 seq-major cross", dtype.BF16, 1, 3, 21, 90, 64, true, false, 0, ops.WanAttentionBF16},
		{"bf16 prior", dtype.BF16, 1, 2, 9, 9 + 70, 128, false, true, 70, ops.FlashAttentionBF16Prior},
		{"f16 seq-major cross", dtype.F16, 2, 2, 17, 45, 64, true, false, 0,
			func(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
				return ops.FlashAttentionF16SeqMajor(q, k, v, false)
			}},
	} {
		t.Run(c.name, func(t *testing.T) {
			qd := []int{c.B, c.H, c.S, c.D}
			kd := []int{c.B, c.H, c.Sk, c.D}
			if c.seqMajor {
				qd, kd = []int{c.B, c.S, c.H, c.D}, []int{c.B, c.Sk, c.H, c.D}
			}
			q, k, v := rand16(t, c.dt, qd, 200), rand16(t, c.dt, kd, 201), rand16(t, c.dt, kd, 202)
			registry.FallbackCounts(device.KindMetal, true)
			got, err := c.fn(toGPU(t, q, g), toGPU(t, k, g), toGPU(t, v, g))
			if err != nil {
				t.Fatal(err)
			}
			if fb := registry.FallbackCounts(device.KindMetal, true); len(fb) > 0 {
				t.Errorf("%s: %s", c.name, devtest.FallbackSummary(fb))
			}
			if !got.Shape().Equal(q.Shape()) {
				t.Fatalf("out %v, want %v", got.Shape(), q.Shape())
			}
			want := attnRef(anyToF32(t, q), anyToF32(t, k), anyToF32(t, v), c.B, c.H, c.S, c.Sk, c.D, c.seqMajor, c.causal, c.prior)
			tol := 2e-5 // F32 out: the F32 sums' rounding
			if c.dt == dtype.F16 {
				if got.DType() != dtype.F16 {
					t.Fatalf("F16 attention out %v, want F16", got.DType())
				}
				w16 := castCPU(t, mustNew(t, want, q.Shape().Dims(), device.CPU()), dtype.F16)
				want, tol = anyToF32(t, w16), tol16(dtype.F16)
			} else if got.DType() != dtype.F32 {
				t.Fatalf("BF16 attention out %v, want F32", got.DType())
			}
			assertClose(t, c.name, want, anyToF32(t, got), tol)
		})
	}
	// Any head dim up to 512 on Metal (the registry call; ops takes
	// CUDA's 64 / 128 / 256): D 40, seq-major, F16 in and out.
	t.Run("f16 d40 registry", func(t *testing.T) {
		B, S, H, D := 1, 19, 2, 40
		q, k, v := rand16(t, dtype.F16, []int{B, S, H, D}, 210), rand16(t, dtype.F16, []int{B, S, H, D}, 211), rand16(t, dtype.F16, []int{B, S, H, D}, 212)
		kern, err := registry.Lookup(registry.Key{Op: "flash_attention_bf16", Dev: device.KindMetal, DType: dtype.F16})
		if err != nil {
			t.Fatal(err)
		}
		out, err := tensor.Empty(dtype.F16, q.Shape().Dims(), g)
		if err != nil {
			t.Fatal(err)
		}
		if err := kern(&registry.Context{Inputs: []*tensor.Tensor{toGPU(t, q, g), toGPU(t, k, g), toGPU(t, v, g)}, Output: out,
			Attrs: map[string]any{"scale": 1 / math.Sqrt(float64(D)), "causal": true, "seq_major": true}}); err != nil {
			t.Fatal(err)
		}
		want := attnRef(anyToF32(t, q), anyToF32(t, k), anyToF32(t, v), B, H, S, S, D, true, true, 0)
		w16 := castCPU(t, mustNew(t, want, q.Shape().Dims(), device.CPU()), dtype.F16)
		assertClose(t, "f16 d40", anyToF32(t, w16), anyToF32(t, out), tol16(dtype.F16))
	})
}

func TestHalfConvNormParity(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		tol := tol16(dt)
		x1 := rand16(t, dt, []int{2, 3, 20}, 220)
		w1 := rand16(t, dt, []int{4, 3, 3}, 221)
		b1 := rand16(t, dt, []int{4}, 222)
		for _, c := range []struct{ stride, pad int }{{1, 1}, {2, 0}, {2, 2}} {
			t.Run(dt.String()+"/conv1d", func(t *testing.T) {
				parity16(t, "conv1d", []*tensor.Tensor{x1, w1, b1}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
					return ops.Conv1d(xs[0], xs[1], xs[2], c.stride, c.pad)
				}, tol, viaF32)
			})
		}
		t.Run(dt.String()+"/conv1d-nobias", func(t *testing.T) {
			parity16(t, "conv1d", []*tensor.Tensor{x1, w1}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.Conv1d(xs[0], xs[1], nil, 1, 1)
			}, tol, viaF32)
		})
		x2 := rand16(t, dt, []int{2, 3, 9, 11}, 230)
		w2 := rand16(t, dt, []int{20, 3, 3, 3}, 231)
		b2 := rand16(t, dt, []int{20}, 232)
		b2f := mustNew(t, randF32(20, 233), []int{20}, device.CPU()) // an F32 bias stays F32
		for _, c := range []struct{ stride, pad, dil [2]int }{
			{[2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}}, {[2]int{2, 1}, [2]int{1, 2}, [2]int{1, 1}}, {[2]int{1, 1}, [2]int{2, 2}, [2]int{2, 2}},
		} {
			for name, b := range map[string]*tensor.Tensor{"bias16": b2, "biasF32": b2f} {
				t.Run(dt.String()+"/conv2d-"+name, func(t *testing.T) {
					parity16(t, "conv2d", []*tensor.Tensor{x2, w2, b}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
						return ops.Conv2dDilated(xs[0], xs[1], xs[2], c.stride, c.pad, c.dil, 1)
					}, tol, viaF32)
				})
			}
		}
		t.Run(dt.String()+"/conv2d-nobias", func(t *testing.T) {
			parity16(t, "conv2d", []*tensor.Tensor{x2, w2}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.Conv2d(xs[0], xs[1], nil, [2]int{1, 1}, [2]int{0, 0})
			}, tol, viaF32)
		})
		xg := rand16(t, dt, []int{2, 6, 5, 7}, 240)
		gg := rand16(t, dt, []int{6}, 241)
		bg := rand16(t, dt, []int{6}, 242)
		for _, groups := range []int{1, 3, 6} {
			t.Run(dt.String()+"/groupnorm", func(t *testing.T) {
				parity16(t, "groupnorm", []*tensor.Tensor{xg, gg, bg}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
					return ops.GroupNorm(xs[0], xs[1], xs[2], groups, 1e-5)
				}, tol, viaF32)
			})
		}
	}
}

// i64 is vals as an I64 tensor on the CPU.
func i64(t *testing.T, vals []int64, dims []int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(vals, dims, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// randIdx is n indices in [0, hi), deterministic, with repeats.
func randIdx(n, hi int, seed uint64) []int64 {
	out := make([]int64, n)
	for i, v := range randF32(n, seed) {
		out[i] = min(int64((v+2)/4*float32(hi)), int64(hi-1))
	}
	return out
}

func TestHalfIndexParity(t *testing.T) {
	// src (3, 7, 5) along dim 1; gather 6 rows; scatter into base (3, 4, 5).
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16, dtype.F32, dtype.I32, dtype.F64, dtype.I64} {
		base := castTo(t, mustNew(t, randF32(3*4*5, 250), []int{3, 4, 5}, device.CPU()), dt)
		src := castTo(t, mustNew(t, randF32(3*7*5, 251), []int{3, 7, 5}, device.CPU()), dt)
		if dt == dtype.I32 || dt == dtype.I64 { // integers with more spread than -2..2
			scaled, err := ops.Affine(mustNew(t, randF32(3*7*5, 251), []int{3, 7, 5}, device.CPU()), 1000, 0)
			if err != nil {
				t.Fatal(err)
			}
			src = castTo(t, scaled, dt)
		}
		gIdx := i64(t, randIdx(3*6*5, 7, 252), []int{3, 6, 5})
		t.Run(dt.String()+"/gather", func(t *testing.T) {
			parityExact(t, "gather", []*tensor.Tensor{src, gIdx}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Gather(xs[0], xs[1], 1) })
		})
		// indices narrower than src off dim (the device path narrows src).
		nIdx := i64(t, randIdx(2*6*3, 7, 253), []int{2, 6, 3})
		t.Run(dt.String()+"/gather-narrow", func(t *testing.T) {
			parityExact(t, "gather", []*tensor.Tensor{src, nIdx}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Gather(xs[0], xs[1], 1) })
		})
		sIdx := i64(t, randIdx(3*7*5, 4, 254), []int{3, 7, 5}) // repeats: the last write wins, sums in order
		t.Run(dt.String()+"/scatter", func(t *testing.T) {
			parityExact(t, "scatter", []*tensor.Tensor{base, sIdx, src}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Scatter(xs[0], xs[1], xs[2], 1) })
		})
		if dt == dtype.F64 || dt == dtype.I64 {
			continue // their adds stay on the CPU
		}
		t.Run(dt.String()+"/scatter_add", func(t *testing.T) {
			parityExact(t, "scatter_add", []*tensor.Tensor{base, sIdx, src}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.ScatterAdd(xs[0], xs[1], xs[2], 1)
			})
		})
		i1 := i64(t, []int64{3, 0, 3, 1, 2, 3, 0}, []int{7})
		t.Run(dt.String()+"/index_add", func(t *testing.T) {
			parityExact(t, "index_add", []*tensor.Tensor{base, i1, src}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.IndexAdd(xs[0], xs[1], xs[2], 1)
			})
		})
		// dim 0 and the last dim (inner 1).
		i0 := i64(t, []int64{2, 0, 2}, []int{3})
		b0 := castTo(t, mustNew(t, randF32(3*7*5, 255), []int{3, 7, 5}, device.CPU()), dt)
		t.Run(dt.String()+"/index_add-dim0", func(t *testing.T) {
			parityExact(t, "index_add", []*tensor.Tensor{b0, i0, src}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.IndexAdd(xs[0], xs[1], xs[2], 0)
			})
		})
		lIdx := i64(t, randIdx(3*7*5, 5, 256), []int{3, 7, 5})
		t.Run(dt.String()+"/scatter_add-last", func(t *testing.T) {
			parityExact(t, "scatter_add", []*tensor.Tensor{b0, lIdx, src}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.ScatterAdd(xs[0], xs[1], xs[2], 2)
			})
		})
	}
}

func TestHalfCastParity(t *testing.T) {
	cpu := device.CPU()
	vals := []float32{0, float32(math.Copysign(0, -1)), 1, -1, 447.9, 448, 449, 464, 480, 1e9, -1e9, 65504, 70000, 1e-6, 6e-8, 1e-40,
		float32(math.Inf(1)), float32(math.Inf(-1)), 0.015625, 0.0156249, 0.001953125, 0.0009765625, 0.0029296875, 0.00390625,
		1.0625, 1.1875, 3e-4, 2.5, 240, 232, 208, 216, 1.00390625, 1.01171875}
	for i, v := range randF32(2000, 260) {
		vals = append(vals, v*float32(1+i%300)) // up to +-600: past 448
	}
	for _, v := range randF32(1000, 261) {
		vals = append(vals, v/40) // small: F8 subnormals
	}
	f := mustNew(t, vals, []int{len(vals)}, cpu)
	withNaN := mustNew(t, append([]float32{float32(math.NaN()), float32(-math.NaN())}, vals...), []int{len(vals) + 2}, cpu)
	t.Run("F32->F8E4M3", func(t *testing.T) {
		parityExact(t, "cast", []*tensor.Tensor{withNaN}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Cast(xs[0], dtype.F8E4M3) })
	})
	for _, from := range []dtype.DType{dtype.BF16, dtype.F16} {
		x := castTo(t, f, from)
		for _, to := range []dtype.DType{dtype.BF16, dtype.F16, dtype.F8E4M3} {
			if to == from {
				continue
			}
			t.Run(from.String()+"->"+to.String(), func(t *testing.T) {
				parityExact(t, "cast", []*tensor.Tensor{x}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Cast(xs[0], to) })
			})
		}
	}

	// quant_act_f8 (ops.QuantAct's FP8 rounding): the scale and every code
	// as the CPU's.
	g := metalOrSkip(t)
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		for _, dims := range [][]int{{33, 64}, {300, 256}, {4, 16}} {
			n := dims[0] * dims[1]
			xv := randF32(n, uint64(270+n))
			if dims[0] == 4 {
				clear(xv) // all zeros: scale 1
			}
			x := castTo(t, mustNew(t, xv, dims, cpu), dt)
			run := func(dev device.Device) (scale float32, codes []byte) {
				xd := toGPU(t, x, dev)
				s, err := tensor.Zeros(dtype.F32, []int{1}, dev)
				if err != nil {
					t.Fatal(err)
				}
				out, err := tensor.Empty(dtype.F8E4M3, []int{n + 32}, dev)
				if err != nil {
					t.Fatal(err)
				}
				k, err := registry.Lookup(registry.Key{Op: "quant_act_f8", Dev: dev.Kind(), DType: dt})
				if err != nil {
					t.Fatal(err)
				}
				if err := k(&registry.Context{Inputs: []*tensor.Tensor{xd, s}, Output: out}); err != nil {
					t.Fatal(err)
				}
				return anyToF32(t, s)[0], hostBytes(t, out)[:n]
			}
			ws, wc := run(cpu)
			registry.FallbackCounts(device.KindMetal, true)
			gs, gc := run(g)
			if fb := registry.FallbackCounts(device.KindMetal, true); len(fb) > 0 {
				t.Errorf("quant_act_f8: %s", devtest.FallbackSummary(fb))
			}
			if gs != ws {
				t.Errorf("quant_act_f8 %v %v: scale %v, CPU %v", dt, dims, gs, ws)
			}
			bad := 0
			for i := range wc {
				if wc[i] != gc[i] {
					if bad < 5 {
						t.Errorf("quant_act_f8 %v %v: code %d = %#x, CPU %#x", dt, dims, i, gc[i], wc[i])
					}
					bad++
				}
			}
			if bad > 0 {
				t.Errorf("quant_act_f8 %v %v: %d of %d codes differ", dt, dims, bad, n)
			}
		}
	}
}

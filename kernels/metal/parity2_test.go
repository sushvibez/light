//go:build darwin && arm64 && !nometal

package metal_test

import (
	"bytes"
	"errors"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Phase 2 kernels (gather.go, conv.go): layout ops must match the CPU bit
// for bit, arithmetic ones within a tolerance.

// hostBytes is x's packed bytes on the CPU.
func hostBytes(t *testing.T, x *tensor.Tensor) []byte {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c, err = c.Contiguous(); err != nil {
		t.Fatal(err)
	}
	off := c.DType().ByteSize(c.Offset())
	return c.Storage().CPUBytes()[off : off+c.DType().ByteSize(c.NumElements())]
}

// parityExact runs fn on CPU inputs and on their Metal copies and wants
// the same shape, dtype and bytes, with the op on Metal (no CPU fallback).
func parityExact(t *testing.T, name string, ins []*tensor.Tensor, fn func(xs ...*tensor.Tensor) (*tensor.Tensor, error)) {
	t.Helper()
	g := metalOrSkip(t)
	want, err := fn(ins...)
	if err != nil {
		t.Fatalf("%s CPU: %v", name, err)
	}
	gins := make([]*tensor.Tensor, len(ins))
	for i, x := range ins {
		gins[i] = toGPU(t, x, g)
	}
	registry.FallbackCounts(device.KindMetal, true)
	got, err := fn(gins...)
	if err != nil {
		t.Fatalf("%s Metal: %v", name, err)
	}
	if fb := registry.FallbackCounts(device.KindMetal, true); len(fb) > 0 {
		t.Errorf("%s: ran through the CPU fallback: %v", name, fb)
	}
	if got.Device().Kind() != device.KindMetal || got.DType() != want.DType() || !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: Metal %v %v %v, CPU %v %v", name, got.Device(), got.DType(), got.Shape(), want.DType(), want.Shape())
	}
	wb, gb := hostBytes(t, want), hostBytes(t, got)
	if !bytes.Equal(wb, gb) {
		bad := 0
		for i := range wb {
			if wb[i] != gb[i] {
				if bad < 5 {
					t.Errorf("%s: byte %d CPU=%#x Metal=%#x", name, i, wb[i], gb[i])
				}
				bad++
			}
		}
		t.Errorf("%s: %d of %d bytes differ", name, bad, len(wb))
	}
}

func castTo(t *testing.T, x *tensor.Tensor, dt dtype.DType) *tensor.Tensor {
	t.Helper()
	y, err := ops.Cast(x, dt)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

func TestIndexSelectParity(t *testing.T) {
	cpu := device.CPU()
	table := mustNew(t, randF32(50*12, 80), []int{50, 12}, cpu)
	ids64, _ := tensor.New([]int64{3, 0, 49, 7, 7, 21}, []int{6}, cpu)
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.F16, dtype.I64} {
		tb := castTo(t, table, dt)
		t.Run(dt.String(), func(t *testing.T) {
			parityExact(t, "index_select/"+dt.String(), []*tensor.Tensor{tb, ids64}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.IndexSelect(xs[0], xs[1])
			})
		})
	}
	// An odd row of 16-bit elements moves in 2-byte units.
	odd := castTo(t, mustNew(t, randF32(9*5, 81), []int{9, 5}, cpu), dtype.BF16)
	t.Run("odd-bf16-rows", func(t *testing.T) {
		ids, _ := tensor.New([]int64{8, 0, 4}, []int{3}, cpu)
		parityExact(t, "index_select/odd", []*tensor.Tensor{odd, ids}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
			return ops.IndexSelect(xs[0], xs[1])
		})
	})
}

func TestConcatParity(t *testing.T) {
	cpu := device.CPU()
	a := mustNew(t, randF32(2*3*4, 82), []int{2, 3, 4}, cpu)
	b := mustNew(t, randF32(2*5*4, 83), []int{2, 5, 4}, cpu)
	c := mustNew(t, randF32(2*3*7, 84), []int{2, 3, 7}, cpu)
	d := mustNew(t, randF32(1*3*4, 85), []int{1, 3, 4}, cpu)
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.I64, dtype.U8} {
		cases := []struct {
			name string
			ins  []*tensor.Tensor
			axis int
		}{{"axis1", []*tensor.Tensor{a, b, a}, 1}, {"axis-1", []*tensor.Tensor{a, c}, -1}, {"axis0", []*tensor.Tensor{a, d}, 0}}
		for _, cs := range cases {
			ins := make([]*tensor.Tensor, len(cs.ins))
			for i, x := range cs.ins {
				ins[i] = castTo(t, x, dt)
			}
			t.Run(dt.String()+"/"+cs.name, func(t *testing.T) {
				parityExact(t, "concat", ins, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Concat(xs, cs.axis) })
			})
		}
	}
}

func TestPadUpsampleParity(t *testing.T) {
	cpu := device.CPU()
	x := mustNew(t, randF32(2*3*5*4, 86), []int{2, 3, 5, 4}, cpu)
	for _, c := range []struct{ dim, l, r int }{{0, 1, 0}, {1, 2, 3}, {2, 0, 2}, {-1, 3, 1}} {
		t.Run("pad", func(t *testing.T) {
			parityExact(t, "pad", []*tensor.Tensor{x}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Pad(xs[0], c.dim, c.l, c.r) })
		})
	}
	t.Run("pad-i64", func(t *testing.T) {
		parityExact(t, "pad/i64", []*tensor.Tensor{castTo(t, x, dtype.I64)}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Pad(xs[0], 2, 1, 1) })
	})
	for _, s := range [][2]int{{2, 2}, {1, 3}, {3, 1}} {
		t.Run("upsample_nearest", func(t *testing.T) {
			parityExact(t, "upsample_nearest", []*tensor.Tensor{x}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.UpsampleNearest(xs[0], s) })
		})
	}
}

func TestWhereCompareParity(t *testing.T) {
	cpu := device.CPU()
	a := mustNew(t, randF32(4*6, 87), []int{4, 6}, cpu)
	b := mustNew(t, randF32(6, 88), []int{6}, cpu)
	col := mustNew(t, randF32(4, 89), []int{4, 1}, cpu)
	cmps := map[string]func(a, b *tensor.Tensor) (*tensor.Tensor, error){
		"lt": ops.LT, "le": ops.LE, "gt": ops.GT, "ge": ops.GE, "eq": ops.EQ, "ne": ops.NE,
	}
	for name, fn := range cmps {
		for _, dt := range []dtype.DType{dtype.F32, dtype.I64, dtype.I32} {
			// Integer casts truncate to a few values, so eq / ne see ties.
			x, y := castTo(t, a, dt), castTo(t, b, dt)
			t.Run(name+"/"+dt.String(), func(t *testing.T) {
				parityExact(t, name, []*tensor.Tensor{x, y}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return fn(xs[0], xs[1]) })
			})
		}
	}
	cond, err := ops.GT(a, col)
	if err != nil {
		t.Fatal(err)
	}
	other, err := ops.LT(a, b)
	if err != nil {
		t.Fatal(err)
	}
	t.Run("logical", func(t *testing.T) {
		parityExact(t, "logical_and", []*tensor.Tensor{cond, other}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.LogicalAnd(xs[0], xs[1]) })
		parityExact(t, "logical_or", []*tensor.Tensor{cond, other}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.LogicalOr(xs[0], xs[1]) })
		parityExact(t, "logical_not", []*tensor.Tensor{cond}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.LogicalNot(xs[0]) })
	})
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.I64} {
		x, y := castTo(t, a, dt), castTo(t, b, dt)
		t.Run("where/"+dt.String(), func(t *testing.T) {
			parityExact(t, "where", []*tensor.Tensor{cond, x, y}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Where(xs[0], xs[1], xs[2]) })
		})
	}
}

func TestConv1d3dParity(t *testing.T) {
	cpu := device.CPU()
	x1 := mustNew(t, randF32(2*5*37, 90), []int{2, 5, 37}, cpu)
	w1 := mustNew(t, randF32(7*5*3, 91), []int{7, 5, 3}, cpu)
	b1 := mustNew(t, randF32(7, 92), []int{7}, cpu)
	for _, c := range []struct{ stride, pad int }{{1, 1}, {2, 0}, {3, 2}} {
		t.Run("conv1d", func(t *testing.T) {
			parityN(t, "conv1d", []*tensor.Tensor{x1, w1, b1}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.Conv1d(xs[0], xs[1], xs[2], c.stride, c.pad)
			}, 1e-5)
		})
	}
	t.Run("conv1d-nobias", func(t *testing.T) {
		parity2(t, "conv1d", x1, w1, func(a, w *tensor.Tensor) (*tensor.Tensor, error) { return ops.Conv1d(a, w, nil, 1, 0) }, 1e-5)
	})
	x3 := mustNew(t, randF32(1*3*5*6*7, 93), []int{1, 3, 5, 6, 7}, cpu)
	w3 := mustNew(t, randF32(4*3*3*3*3, 94), []int{4, 3, 3, 3, 3}, cpu)
	b3 := mustNew(t, randF32(4, 95), []int{4}, cpu)
	for _, c := range []struct{ stride, pad [3]int }{{[3]int{1, 1, 1}, [3]int{1, 1, 1}}, {[3]int{1, 2, 2}, [3]int{0, 1, 1}}, {[3]int{2, 1, 1}, [3]int{2, 0, 0}}} {
		t.Run("conv3d", func(t *testing.T) {
			parityN(t, "conv3d", []*tensor.Tensor{x3, w3, b3}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.Conv3d(xs[0], xs[1], xs[2], c.stride, c.pad)
			}, 1e-5)
		})
	}
	// The fused form is declined on Metal: Pad, Conv3d, SiLU, Add instead.
	t.Run("conv3d_fused", func(t *testing.T) {
		parityN(t, "conv3d_fused", []*tensor.Tensor{x3, w3, b3}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
			return ops.Conv3dFused(xs[0], xs[1], xs[2], [3]int{1, 1, 1}, [3]int{0, 1, 1}, ops.ConvFusion{Act: "silu", CausalPad: 2})
		}, 1e-5)
	})
}

func TestCausalConvDeltaParity(t *testing.T) {
	cpu := device.CPU()
	const B, C, T, K = 2, 6, 9, 4
	x := mustNew(t, randF32(B*C*T, 96), []int{B, C, T}, cpu)
	w := mustNew(t, randF32(C*K, 97), []int{C, K}, cpu)
	st := mustNew(t, randF32(B*C*(K-1), 98), []int{B, C, K - 1}, cpu)
	for _, silu := range []bool{false, true} {
		t.Run("causal_conv1d", func(t *testing.T) {
			parityN(t, "causal_conv1d", []*tensor.Tensor{x, w, st}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				out, _, err := ops.CausalConv1dDepthwise(xs[0], xs[1], xs[2], silu)
				return out, err
			}, 1e-5)
			parityN(t, "causal_conv1d state", []*tensor.Tensor{x, w, st}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				_, ns, err := ops.CausalConv1dDepthwise(xs[0], xs[1], xs[2], silu)
				return ns, err
			}, 0)
		})
	}
	// One token in place (the decode step): the state is read and rewritten.
	x1 := mustNew(t, randF32(B*C, 99), []int{B, C, 1}, cpu)
	t.Run("causal_conv1d-inplace", func(t *testing.T) {
		parityN(t, "causal_conv1d in place", []*tensor.Tensor{x1, w, st}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
			s, err := ops.Affine(xs[2], 1, 0) // a copy: keep the input intact for the other device
			if err != nil {
				return nil, err
			}
			out, err := ops.CausalConv1dDepthwiseInPlace(xs[0], xs[1], s, true)
			if err != nil {
				return nil, err
			}
			return ops.Concat([]*tensor.Tensor{out, s}, 2)
		}, 1e-5)
	})

	const H, dk, dv = 3, 16, 24
	// q, k scaled so that |k|^2 < 1 keeps the unnormalised rule stable.
	small := func(n int, seed uint64) []float32 {
		x := randF32(n, seed)
		for i := range x {
			x[i] *= 0.1
		}
		return x
	}
	q := mustNew(t, small(B*T*H*dk, 100), []int{B, T, H, dk}, cpu)
	k := mustNew(t, small(B*T*H*dk, 101), []int{B, T, H, dk}, cpu)
	v := mustNew(t, randF32(B*T*H*dv, 102), []int{B, T, H, dv}, cpu)
	gs := randF32(B*T*H, 103)
	bs := randF32(B*T*H, 104)
	for i := range gs {
		gs[i] = -0.1 * (gs[i] + 2) // log decay in [-0.4, 0]
		bs[i] = 0.25 * (bs[i] + 2) // beta in [0, 1]
	}
	g := mustNew(t, gs, []int{B, T, H}, cpu)
	beta := mustNew(t, bs, []int{B, T, H}, cpu)
	s0 := mustNew(t, randF32(B*H*dk*dv, 105), []int{B, H, dk, dv}, cpu)
	for _, l2 := range []bool{false, true} {
		opts := ops.GatedDeltaOptions{QKL2Norm: l2, Mode: ops.GatedDeltaRecurrent}
		t.Run("gated_delta", func(t *testing.T) {
			parityN(t, "gated_delta out", []*tensor.Tensor{q, k, v, g, beta, s0}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				out, _, err := ops.GatedDeltaRule(xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], opts)
				return out, err
			}, 1e-4)
			parityN(t, "gated_delta state", []*tensor.Tensor{q, k, v, g, beta, s0}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				_, fin, err := ops.GatedDeltaRule(xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], opts)
				return fin, err
			}, 1e-4)
		})
	}
}

// Assign into a strided view (the pitched-copy hook), and the decode step
// with kv_append and decode_attn declined: KVAppend's Narrow + Assign and
// DecodeAttention's composed matmul / softmax path.
func TestAssignDecodeParity(t *testing.T) {
	cpu := device.CPU()
	const B, KH, NH, capacity, HD = 1, 2, 4, 8, 16
	buf := mustNew(t, randF32(2*3*8*4, 107), []int{2, 3, 8, 4}, cpu)
	row := mustNew(t, randF32(2*3*1*4, 108), []int{2, 3, 1, 4}, cpu)
	t.Run("assign", func(t *testing.T) {
		parityExact(t, "assign", []*tensor.Tensor{buf, row}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
			b, err := ops.Affine(xs[0], 1, 0) // a fresh copy to write into
			if err != nil {
				return nil, err
			}
			view, err := b.Narrow(2, 5, 1)
			if err != nil {
				return nil, err
			}
			return b, view.Assign(xs[1])
		})
	})
	kb := mustNew(t, randF32(B*KH*capacity*HD, 109), []int{B, KH, capacity, HD}, cpu)
	vb := mustNew(t, randF32(B*KH*capacity*HD, 110), []int{B, KH, capacity, HD}, cpu)
	k := mustNew(t, randF32(B*KH*HD, 111), []int{B, KH, 1, HD}, cpu)
	v := mustNew(t, randF32(B*KH*HD, 112), []int{B, KH, 1, HD}, cpu)
	q := mustNew(t, randF32(B*NH*HD, 113), []int{B, NH, 1, HD}, cpu)
	pos, _ := tensor.New([]int64{5}, []int{1}, cpu)
	for _, window := range []int{0, 3} {
		t.Run("decode", func(t *testing.T) {
			parityN(t, "decode_attn", []*tensor.Tensor{kb, vb, k, v, q, pos}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				kc, err := ops.Affine(xs[0], 1, 0)
				if err != nil {
					return nil, err
				}
				vc, err := ops.Affine(xs[1], 1, 0)
				if err != nil {
					return nil, err
				}
				if err := ops.KVAppend(kc, vc, xs[2], xs[3], xs[5]); err != nil {
					return nil, err
				}
				return ops.DecodeAttention(xs[4], kc, vc, xs[5], 0.25, window)
			}, 1e-5)
		})
	}
}

// The fallback counts ops without a Metal kernel and declines the optional
// fused ones.
func TestFallbackAccounting(t *testing.T) {
	g := metalOrSkip(t)
	x := toGPU(t, mustNew(t, randF32(4*9, 106), []int{4, 9}, device.CPU()), g)
	registry.FallbackCounts(device.KindMetal, true)
	if _, err := ops.Argmax(x, 1, false); err != nil {
		t.Fatal(err)
	}
	if fb := registry.FallbackCounts(device.KindMetal, true); fb["argmax/F32"] != 1 {
		t.Errorf("fallback tally %v, want argmax/F32 once", fb)
	}
	for _, op := range []string{"decode_attn", "kv_append", "conv3d_fused", "rope_partial", "gated_delta_rule_fused"} {
		if _, err := registry.Lookup(registry.Key{Op: op, Dev: device.KindMetal, DType: dtype.F32}); !errors.Is(err, registry.ErrKernelNotFound) {
			t.Errorf("%s on Metal: %v, want kernel not found (declined)", op, err)
		}
	}
}

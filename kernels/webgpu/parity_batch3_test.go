//go:build !nowebgpu

package webgpu_test

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// randIdx is n I64 indices in [0, hi) on the CPU (seeded, so duplicates
// are certain when n > hi).
func randIdx(t *testing.T, n, hi int, seed uint64, dims ...int) *tensor.Tensor {
	t.Helper()
	r := rand.New(rand.NewPCG(seed, seed+1))
	v := make([]int64, n)
	for i := range v {
		v[i] = int64(r.IntN(hi))
	}
	x, err := tensor.New(v, dims, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func toGPU(t *testing.T, gpu device.Device, xs ...*tensor.Tensor) []*tensor.Tensor {
	t.Helper()
	out := make([]*tensor.Tensor, len(xs))
	for i, x := range xs {
		if x == nil {
			continue
		}
		g, err := x.To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		out[i] = g
	}
	return out
}

// parityN runs fn on the CPU inputs and on their WebGPU copies.
func parityN(t *testing.T, name string, tol float64, fn func(xs []*tensor.Tensor) (*tensor.Tensor, error), xs ...*tensor.Tensor) {
	t.Helper()
	gpu := gpuOrSkip(t)
	want, err := fn(xs)
	if err != nil {
		t.Fatalf("%s CPU: %v", name, err)
	}
	got, err := fn(toGPU(t, gpu, xs...))
	if err != nil {
		t.Fatalf("%s WebGPU: %v", name, err)
	}
	if got.Device().Kind() != device.KindWebGPU {
		t.Fatalf("%s: output on %v", name, got.Device())
	}
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: shape CPU=%v GPU=%v", name, want.Shape(), got.Shape())
	}
	assertClose(t, name, toCPUF32(t, want), toCPUF32(t, got), tol)
}

func TestGatherScatterParity(t *testing.T) {
	cpu := device.CPU()
	src := mustNew(t, randF32(3*5*4, 301), []int{3, 5, 4}, cpu)
	for _, c := range []struct {
		name string
		idx  []int
		dim  int
	}{
		{"dim1", []int{3, 7, 4}, 1},
		{"dim0", []int{6, 5, 4}, 0},
		{"dim2", []int{3, 5, 9}, 2},
		{"narrow", []int{2, 6, 3}, 1}, // index smaller than src off dim
	} {
		n := c.idx[0] * c.idx[1] * c.idx[2]
		idx := randIdx(t, n, src.Dim(c.dim), 302, c.idx...)
		t.Run("gather/"+c.name, func(t *testing.T) {
			parityN(t, "gather", 0, func(x []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Gather(x[0], x[1], c.dim) }, src, idx)
		})
	}
	// scatter, scatter_add, index_add with duplicate indices.
	for _, dim := range []int{0, 1, 2} {
		bd := []int{3, 5, 4}
		sd := []int{3, 5, 4}
		sd[dim] = 11
		base := mustNew(t, randF32(3*5*4, 303), bd, cpu)
		s := mustNew(t, randF32(sd[0]*sd[1]*sd[2], 304), sd, cpu)
		idx := randIdx(t, sd[0]*sd[1]*sd[2], bd[dim], 305, sd...)
		idx1 := randIdx(t, 11, bd[dim], 306, 11)
		t.Run(fmt.Sprintf("scatter/dim%d", dim), func(t *testing.T) {
			parityN(t, "scatter", 0, func(x []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Scatter(x[0], x[1], x[2], dim) }, base, idx, s)
		})
		t.Run(fmt.Sprintf("scatter_add/dim%d", dim), func(t *testing.T) {
			parityN(t, "scatter_add", 1e-5, func(x []*tensor.Tensor) (*tensor.Tensor, error) { return ops.ScatterAdd(x[0], x[1], x[2], dim) }, base, idx, s)
		})
		t.Run(fmt.Sprintf("index_add/dim%d", dim), func(t *testing.T) {
			parityN(t, "index_add", 1e-5, func(x []*tensor.Tensor) (*tensor.Tensor, error) { return ops.IndexAdd(x[0], x[1], x[2], dim) }, base, idx1, s)
		})
	}
}

func TestConv1dParity(t *testing.T) {
	cpu := device.CPU()
	x := mustNew(t, randF32(2*5*23, 311), []int{2, 5, 23}, cpu)
	w := mustNew(t, randF32(7*5*3, 312), []int{7, 5, 3}, cpu)
	b := mustNew(t, randF32(7, 313), []int{7}, cpu)
	for _, c := range []struct{ stride, pad int }{{1, 0}, {2, 1}, {3, 2}} {
		for _, bias := range []bool{false, true} {
			t.Run(fmt.Sprintf("s%d_p%d_bias%v", c.stride, c.pad, bias), func(t *testing.T) {
				parityN(t, "conv1d", 1e-5, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
					var bb *tensor.Tensor
					if bias {
						bb = xs[2]
					}
					return ops.Conv1d(xs[0], xs[1], bb, c.stride, c.pad)
				}, x, w, b)
			})
		}
	}
}

func TestConvTranspose2dParity(t *testing.T) {
	cpu := device.CPU()
	for _, c := range []struct {
		name  string
		cin   int
		coutG int
		k     [2]int
		opts  ops.ConvTranspose2dOpts
		bias  bool
	}{
		{"plain", 4, 3, [2]int{3, 3}, ops.ConvTranspose2dOpts{}, false},
		{"stride2_pad1_outpad1", 4, 3, [2]int{3, 3}, ops.ConvTranspose2dOpts{Stride: [2]int{2, 2}, Padding: [2]int{1, 1}, OutputPadding: [2]int{1, 1}}, true},
		{"dilation", 4, 2, [2]int{3, 2}, ops.ConvTranspose2dOpts{Stride: [2]int{2, 1}, Dilation: [2]int{2, 3}}, true},
		{"groups", 6, 2, [2]int{4, 4}, ops.ConvTranspose2dOpts{Stride: [2]int{2, 2}, Padding: [2]int{1, 1}, Groups: 3}, true},
	} {
		g := max(c.opts.Groups, 1)
		x := mustNew(t, randF32(2*c.cin*6*7, 321), []int{2, c.cin, 6, 7}, cpu)
		w := mustNew(t, randF32(c.cin*c.coutG*c.k[0]*c.k[1], 322), []int{c.cin, c.coutG, c.k[0], c.k[1]}, cpu)
		b := mustNew(t, randF32(c.coutG*g, 323), []int{c.coutG * g}, cpu)
		t.Run(c.name, func(t *testing.T) {
			parityN(t, "conv_transpose2d", 1e-5, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
				var bb *tensor.Tensor
				if c.bias {
					bb = xs[2]
				}
				return ops.ConvTranspose2d(xs[0], xs[1], bb, c.opts)
			}, x, w, b)
		})
	}
	// ConvTranspose1d rides on the same kernel.
	x := mustNew(t, randF32(2*4*9, 324), []int{2, 4, 9}, cpu)
	w := mustNew(t, randF32(4*3*5, 325), []int{4, 3, 5}, cpu)
	t.Run("1d", func(t *testing.T) {
		parityN(t, "conv_transpose1d", 1e-5, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
			return ops.ConvTranspose1d(xs[0], xs[1], nil, 2, 1, 1, 1, 1)
		}, x, w)
	})
}

func TestKVRingWriteParity(t *testing.T) {
	cpu := device.CPU()
	B, H, T, D, Cap := 2, 3, 4, 5, 8
	ring := mustNew(t, randF32(B*H*Cap*D, 331), []int{B, H, Cap, D}, cpu)
	qkv := mustNew(t, randF32(B*H*T*3*D, 332), []int{B, H, T, 3 * D}, cpu)
	for _, slot0 := range []int{0, 6, -3} {
		t.Run(fmt.Sprintf("slot%d", slot0), func(t *testing.T) {
			parityN(t, "kv_ring_write", 0, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
				r, err := xs[0].Contiguous()
				if err != nil {
					return nil, err
				}
				if r == xs[0] { // write into a copy, not the shared input
					if r, err = tensor.Zeros(dtype.F32, xs[0].Shape().Dims(), xs[0].Device()); err != nil {
						return nil, err
					}
					if err := r.CopyFrom(xs[0]); err != nil {
						return nil, err
					}
				}
				src, err := xs[1].Narrow(3, D, D) // the k part of a fused qkv: strided, offset
				if err != nil {
					return nil, err
				}
				return r, ops.KVRingWrite(r, src, slot0)
			}, ring, qkv)
		})
	}
}

func TestMamba2ConvParity(t *testing.T) {
	cpu := device.CPU()
	m := ops.Mamba2{Heads: 4, HeadDim: 6, Groups: 2, State: 5}
	C := m.ConvDim()
	for _, c := range []struct {
		K, B, T int
		state   bool
	}{{4, 2, 9, true}, {4, 1, 2, true}, {3, 2, 7, false}, {4, 2, 1, true}} {
		proj := mustNew(t, randF32(c.B*c.T*m.Width(), 341), []int{c.B, c.T, m.Width()}, cpu)
		w := mustNew(t, randF32(C*c.K, 342), []int{C, c.K}, cpu)
		b := mustNew(t, randF32(C, 343), []int{C}, cpu)
		st := mustNew(t, randF32(c.B*C*(c.K-1), 344), []int{c.B, C, c.K - 1}, cpu)
		for _, part := range []string{"out", "state"} {
			t.Run(fmt.Sprintf("K%d_B%d_T%d_state%v/%s", c.K, c.B, c.T, c.state, part), func(t *testing.T) {
				parityN(t, "mamba2_conv", 1e-5, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
					var s *tensor.Tensor
					if c.state {
						s = xs[3]
					}
					out, final, err := m.Conv(xs[0], xs[1], xs[2], s, false)
					if part == "state" {
						return final, err
					}
					return out, err
				}, proj, w, b, st)
			})
		}
	}
}

func TestFP8BlockDequantParity(t *testing.T) {
	cpu := device.CPU()
	R, C, bR, bC := 12, 16, 4, 8
	wf := randF32(R*C, 351)
	for i := range wf {
		wf[i] *= 100 // spread over E4M3's range, subnormals included near 0
	}
	wf[0], wf[1] = 1e-3, -2e-3
	w32 := mustNew(t, wf, []int{R, C}, cpu)
	w, err := ops.Cast(w32, dtype.F8E4M3)
	if err != nil {
		t.Fatal(err)
	}
	s := mustNew(t, randF32(R/bR*C/bC, 352), []int{R / bR, C / bC}, cpu)
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		t.Run(dt.String(), func(t *testing.T) {
			parityN(t, "fp8_block_dequant", 0, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
				out, err := ops.DequantizeF8Block(xs[0], xs[1], bR, bC, dt)
				if err != nil || dt == dtype.F32 {
					return out, err
				}
				return ops.Cast(out, dtype.F32) // exact: BF16 widens
			}, w, s)
		})
	}
	// The WebGPU path must really be the fused kernel.
	gpu := gpuOrSkip(t)
	g := toGPU(t, gpu, w, s)
	if _, err := ops.DequantizeF8Block(g[0], g[1], bR, bC, dtype.BF16); err != nil {
		t.Fatal(err)
	}
}

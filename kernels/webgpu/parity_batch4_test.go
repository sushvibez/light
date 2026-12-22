//go:build !nowebgpu

package webgpu_test

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

func toGPU1(t *testing.T, x *tensor.Tensor, gpu device.Device) *tensor.Tensor {
	t.Helper()
	g, err := x.To(gpu)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func toCPUI64(t *testing.T, x *tensor.Tensor) []int64 {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c, err = c.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[int64](c)
}

func TestFlashAttentionParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	for _, c := range []struct{ B, H, S, D int }{{1, 1, 1, 8}, {2, 3, 37, 16}, {1, 2, 130, 64}, {1, 1, 9, 200}} {
		n := c.B * c.H * c.S * c.D
		q := mustNew(t, randF32(n, 501), []int{c.B, c.H, c.S, c.D}, cpu)
		k := mustNew(t, randF32(n, 502), []int{c.B, c.H, c.S, c.D}, cpu)
		v := mustNew(t, randF32(n, 503), []int{c.B, c.H, c.S, c.D}, cpu)
		for _, causal := range []bool{false, true} {
			want, err := ops.FlashAttention(q, k, v, causal)
			if err != nil {
				t.Fatal(err)
			}
			got, err := ops.FlashAttention(toGPU1(t, q, gpu), toGPU1(t, k, gpu), toGPU1(t, v, gpu), causal)
			if err != nil {
				t.Fatal(err)
			}
			assertClose(t, "flash_attention", toCPUF32(t, want), toCPUF32(t, got), 1e-4)
		}
	}
}

func TestAttnDecodeParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	B, H, Cap, D := 2, 3, 70, 24
	// q is position 1 of a (B, H, 3, D) block: an offset, strided view.
	qAll := mustNew(t, randF32(B*H*3*D, 511), []int{B, H, 3, D}, cpu)
	k := mustNew(t, randF32(B*H*Cap*D, 512), []int{B, H, Cap, D}, cpu)
	v := mustNew(t, randF32(B*H*Cap*D, 513), []int{B, H, Cap, D}, cpu)
	qG := toGPU1(t, qAll, gpu)
	kG, vG := toGPU1(t, k, gpu), toGPU1(t, v, gpu)
	for _, n := range []int{1, 63, 70} {
		q, err := qAll.Narrow(2, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		want, err := ops.AttnDecode(q, k, v, n, 0.2)
		if err != nil {
			t.Fatal(err)
		}
		qg, err := qG.Narrow(2, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		got, err := ops.AttnDecode(qg, kG, vG, n, 0.2)
		if err != nil {
			t.Fatal(err)
		}
		assertClose(t, "attn_decode", toCPUF32(t, want), toCPUF32(t, got), 1e-4)
	}
}

func TestSortTopKParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	// Distinct values, then ties (rounded to a few levels): the GPU order
	// must equal the CPU's stable sort, indices included.
	for _, c := range []struct {
		rows, cols int
		ties       bool
	}{{1, 1, false}, {3, 5, false}, {4, 37, false}, {2, 1000, false}, {5, 33, true}, {2, 300, true}} {
		data := randF32(c.rows*c.cols, 520+uint64(c.cols))
		if c.ties {
			for i := range data {
				data[i] = float32(math.Round(float64(data[i])))
			}
		}
		a := mustNew(t, data, []int{c.rows, c.cols}, cpu)
		aG := toGPU1(t, a, gpu)
		for _, desc := range []bool{false, true} {
			wv, wi, err := ops.Sort(a, desc)
			if err != nil {
				t.Fatal(err)
			}
			gv, gi, err := ops.Sort(aG, desc)
			if err != nil {
				t.Fatal(err)
			}
			assertClose(t, "sort values", toCPUF32(t, wv), toCPUF32(t, gv), 0)
			wI, gI := toCPUI64(t, wi), toCPUI64(t, gi)
			for i := range wI {
				if wI[i] != gI[i] {
					t.Fatalf("sort %dx%d desc=%v ties=%v: index[%d] CPU %d GPU %d", c.rows, c.cols, desc, c.ties, i, wI[i], gI[i])
				}
			}
			for _, k := range []int{1, (c.cols + 1) / 2, c.cols} {
				wv, wi, err := ops.TopK(a, k, desc)
				if err != nil {
					t.Fatal(err)
				}
				gv, gi, err := ops.TopK(aG, k, desc)
				if err != nil {
					t.Fatal(err)
				}
				if !gv.Shape().Equal(wv.Shape()) || gv.Device().Kind() != device.KindWebGPU {
					t.Fatalf("topk: shape %v on %v, want %v", gv.Shape(), gv.Device(), wv.Shape())
				}
				assertClose(t, "topk values", toCPUF32(t, wv), toCPUF32(t, gv), 0)
				wI, gI := toCPUI64(t, wi), toCPUI64(t, gi)
				for i := range wI {
					if wI[i] != gI[i] {
						t.Fatalf("topk k=%d: index[%d] CPU %d GPU %d", k, i, wI[i], gI[i])
					}
				}
			}
		}
	}
}

func TestMatMulMixedParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	M, K, N := 13, 37, 21
	a := mustNew(t, randF32(M*K, 530), []int{M, K}, cpu)
	w := mustNew(t, randF32(N*K, 531), []int{N, K}, cpu)
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		w16, err := ops.Cast(w, dt)
		if err != nil {
			t.Fatal(err)
		}
		a16, err := ops.Cast(a, dt)
		if err != nil {
			t.Fatal(err)
		}
		// b as nn.Linear's transposed weight view, and as a packed (K, N).
		wT, _ := w16.Transpose(0, 1)
		wTc, err := wT.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		for _, b := range []*tensor.Tensor{wT, wTc} {
			want, err := ops.MatMulMixed(a, b)
			if err != nil {
				t.Fatal(err)
			}
			var bG *tensor.Tensor
			if b.IsContiguous() {
				bG = toGPU1(t, b, gpu)
			} else {
				bG, _ = toGPU1(t, w16, gpu).Transpose(0, 1)
			}
			got, err := ops.MatMulMixed(toGPU1(t, a, gpu), bG)
			if err != nil {
				t.Fatal(err)
			}
			assertClose(t, "matmul_mixed "+dt.String(), toCPUF32(t, want), toCPUF32(t, got), 1e-4)
			want2, err := ops.MatMulMixedF32Out(a16, b)
			if err != nil {
				t.Fatal(err)
			}
			got2, err := ops.MatMulMixedF32Out(toGPU1(t, a16, gpu), bG)
			if err != nil {
				t.Fatal(err)
			}
			assertClose(t, "matmul_mixed f32 out "+dt.String(), toCPUF32(t, want2), toCPUF32(t, got2), 1e-4)
		}
	}
}

func TestMatMulF8Int8Parity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	M, K, N := 9, 50, 19
	a := mustNew(t, randF32(M*K, 540), []int{M, K}, cpu)
	w := mustNew(t, randF32(N*K, 541), []int{N, K}, cpu)
	a8, as, err := ops.QuantizeF8(a)
	if err != nil {
		t.Fatal(err)
	}
	w8, ws, err := ops.QuantizeF8(w)
	if err != nil {
		t.Fatal(err)
	}
	w8T, _ := w8.Transpose(0, 1)
	want, err := ops.MatMulF8(a8, w8T, as, ws, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	w8G := toGPU1(t, w8, gpu)
	w8GT, _ := w8G.Transpose(0, 1)
	got, err := ops.MatMulF8(toGPU1(t, a8, gpu), w8GT, as, ws, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "matmul_f8", toCPUF32(t, want), toCPUF32(t, got), 1e-4)

	kn := mustNew(t, randF32(K*N, 542), []int{K, N}, cpu)
	q, sc, err := quant.QuantizeInt8PerColumn(kn)
	if err != nil {
		t.Fatal(err)
	}
	want, err = ops.MatMulInt8(a, q, sc)
	if err != nil {
		t.Fatal(err)
	}
	got, err = ops.MatMulInt8(toGPU1(t, a, gpu), toGPU1(t, q, gpu), toGPU1(t, sc, gpu))
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "matmul_int8", toCPUF32(t, want), toCPUF32(t, got), 1e-4)
}

func TestMoEGemmParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	T, E, topk, N, K := 7, 5, 2, 11, 23
	ids := []int64{0, 3, 1, 3, 4, 2, 0, 1, 3, 3, 2, 4, 1, 0}
	tw := randF32(T*topk, 550)
	in := mustNew(t, randF32(T*K, 551), []int{T, K}, cpu)
	w := mustNew(t, randF32(E*N*K, 552), []int{E, N, K}, cpu)
	rc, err := ops.MoERouteFromIDs(ids, tw, T, topk, cpu)
	if err != nil {
		t.Fatal(err)
	}
	rg, err := ops.MoERouteFromIDs(ids, tw, T, topk, gpu)
	if err != nil {
		t.Fatal(err)
	}
	for _, useW := range []bool{false, true} {
		var wc, wg *tensor.Tensor
		if useW {
			wc, wg = rc.Weights, rg.Weights
		}
		want, err := ops.MoEGemm(in, w, rc, wc, topk)
		if err != nil {
			t.Fatal(err)
		}
		got, err := ops.MoEGemm(toGPU1(t, in, gpu), toGPU1(t, w, gpu), rg, wg, topk)
		if err != nil {
			t.Fatal(err)
		}
		assertClose(t, "moe_gemm", toCPUF32(t, want), toCPUF32(t, got), 1e-4)
	}
}

func TestEinsumParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	x := mustNew(t, randF32(3*4*5, 560), []int{3, 4, 5}, cpu)
	y := mustNew(t, randF32(3*5*6, 561), []int{3, 5, 6}, cpu)
	sq := mustNew(t, randF32(6*6, 562), []int{6, 6}, cpu)
	v := mustNew(t, randF32(6, 563), []int{6}, cpu)
	for _, c := range []struct {
		eq  string
		ops []*tensor.Tensor
	}{
		{"bij,bjk->bik", []*tensor.Tensor{x, y}},
		{"bij->jbi", []*tensor.Tensor{x}},
		{"ii->", []*tensor.Tensor{sq}},
		{"ii->i", []*tensor.Tensor{sq}},
		{"ij,j,j->i", []*tensor.Tensor{sq, v, v}},
		{"bij,bjk->", []*tensor.Tensor{x, y}},
	} {
		want, err := ops.Einsum(c.eq, c.ops...)
		if err != nil {
			t.Fatal(err)
		}
		g := make([]*tensor.Tensor, len(c.ops))
		for i, o := range c.ops {
			g[i] = toGPU1(t, o, gpu)
		}
		got, err := ops.Einsum(c.eq, g...)
		if err != nil {
			t.Fatalf("%s: %v", c.eq, err)
		}
		if got.Device().Kind() != device.KindWebGPU || !got.Shape().Equal(want.Shape()) {
			t.Fatalf("%s: %v on %v, want %v", c.eq, got.Shape(), got.Device(), want.Shape())
		}
		assertClose(t, "einsum "+c.eq, toCPUF32(t, want), toCPUF32(t, got), 1e-4)
	}
}

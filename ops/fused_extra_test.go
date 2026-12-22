package ops_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

// The kernels below are registered on the CPU (so the tests exercise them,
// not the composed fallbacks).
func TestFusedExtraCPURegistered(t *testing.T) {
	for _, k := range []registry.Key{
		{Op: "geglu", Dev: device.KindCPU, DType: dtype.F32},
		{Op: "geglu", Dev: device.KindCPU, DType: dtype.BF16},
		{Op: "fp8_block_gemv", Dev: device.KindCPU, DType: dtype.F32},
		{Op: "fp8_block_gemv", Dev: device.KindCPU, DType: dtype.BF16},
		{Op: "moe_gemm_q", Dev: device.KindCPU, DType: dtype.Q4_K},
		{Op: "adamw_update", Dev: device.KindCPU, DType: dtype.F32},
	} {
		if _, err := registry.Lookup(k); err != nil {
			t.Errorf("%v: %v", k, err)
		}
	}
}

// The CPU geglu kernel equals the composed path (GeluErf then Mul on the
// two halves) bit for bit, at F32 and BF16.
func TestGeGLUCPUMatchesComposed(t *testing.T) {
	cpu := device.CPU()
	x := fillT(t, []int{3, 5, 74}, 0.3, cpu)
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		xx, err := ops.Cast(x, dt)
		if err != nil {
			t.Fatal(err)
		}
		got, err := ops.GeGLU(xx)
		if err != nil {
			t.Fatal(err)
		}
		h, _ := xx.Narrow(-1, 0, 37)
		g, _ := xx.Narrow(-1, 37, 37)
		ge, err := ops.GeluErf(g)
		if err != nil {
			t.Fatal(err)
		}
		want, err := ops.Mul(h, ge)
		if err != nil {
			t.Fatal(err)
		}
		a, b := f32s(t, got), f32s(t, want)
		if len(a) != len(b) || len(a) != 3*5*37 {
			t.Fatalf("%v: %d values, want %d", dt, len(a), len(b))
		}
		for i := range a {
			if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
				t.Fatalf("%v [%d]: fused %g, composed %g", dt, i, a[i], b[i])
			}
		}
	}
}

// f8Weight is a random F8E4M3 (N, K) weight (no NaN codes) and its block
// scale (N/bR, K/bC).
func f8Weight(t *testing.T, N, K, bR, bC int) (*tensor.Tensor, *tensor.Tensor) {
	t.Helper()
	rng := rand.New(rand.NewPCG(5, 6))
	codes := make([]byte, N*K)
	for i := range codes {
		c := byte(rng.Uint32())
		if c&0x7F == 0x7F {
			c ^= 1
		}
		codes[i] = c
	}
	w, err := tensor.FromBytes(codes, dtype.F8E4M3, []int{N, K}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	sv := make([]float32, (N/bR)*(K/bC))
	for i := range sv {
		sv[i] = 0.01 + 0.02*rng.Float32()
	}
	s, err := tensor.New(sv, []int{N / bR, K / bC}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return w, s
}

// The CPU fp8_block_gemv: F32 activations give matmul_w8's result, BF16
// activations that result (from the widened activations) rounded to BF16.
func TestFP8BlockGEMVCPU(t *testing.T) {
	cpu := device.CPU()
	M, K, N, bR, bC := 3, 64, 24, 8, 32
	w, s := f8Weight(t, N, K, bR, bC)
	x := fillT(t, []int{M, K}, 0.7, cpu)
	xb, err := ops.Cast(x, dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	xw, err := ops.Cast(xb, dtype.F32) // the BF16 activations, widened
	if err != nil {
		t.Fatal(err)
	}
	f32Out, err := ops.MatMulF8Block(xw, w, s, bR, bC)
	if err != nil {
		t.Fatal(err)
	}
	// Against the dequantized weight in float64.
	dq, err := ops.DequantizeF8Block(w, s, bR, bC, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	ws, xs, got := f32s(t, dq), f32s(t, xw), f32s(t, f32Out)
	for m := range M {
		for n := range N {
			var acc float64
			for k := range K {
				acc += float64(xs[m*K+k]) * float64(ws[n*K+k])
			}
			if d := math.Abs(acc - float64(got[m*N+n])); d > 1e-4*(1+math.Abs(acc)) {
				t.Fatalf("F32 [%d, %d] = %g, want %g", m, n, got[m*N+n], acc)
			}
		}
	}
	bOut, err := ops.MatMulF8Block(xb, w, s, bR, bC)
	if err != nil {
		t.Fatal(err)
	}
	if bOut.DType() != dtype.BF16 {
		t.Fatalf("BF16 activations gave %v", bOut.DType())
	}
	b := f32s(t, bOut)
	for i, v := range got {
		if want := dtype.BFloat16(dtype.BF16FromF32(v)).ToF32(); math.Float32bits(b[i]) != math.Float32bits(want) {
			t.Fatalf("BF16 [%d] = %g, want %g", i, b[i], want)
		}
	}
}

// The CPU moe_gemm_q equals moe_gemm on the dequantized stack (both F32
// dot products of the same values), per token and per pair with weights.
func TestMoEGemmQCPUMatchesDequantized(t *testing.T) {
	cpu := device.CPU()
	T, E, K, N, topk := 13, 4, 256, 24, 2
	x := fillT(t, []int{T, K}, 0.2, cpu)
	xp := fillT(t, []int{T * topk, K}, 0.4, cpu)
	logits := fillT(t, []int{T, E}, 0.9, cpu)
	probs, _ := ops.Softmax(logits, -1)
	route, err := ops.MoERoute(probs, topk, true)
	if err != nil {
		t.Fatal(err)
	}
	seed := uint32(9)
	next := func() byte { seed = seed*1664525 + 1013904223; return byte(seed >> 24) }
	for _, dt := range []dtype.DType{dtype.Q4_0, dtype.Q5_0, dtype.Q8_0, dtype.Q4_K, dtype.Q6_K} {
		var w *tensor.Tensor
		if dt == dtype.Q4_K || dt == dtype.Q6_K {
			bb := dt.BlockBytes()
			nb := E * N * K / dt.BlockElems()
			buf := make([]byte, nb*bb)
			for i := range buf {
				buf[i] = next()
			}
			for b := range nb {
				blk := buf[b*bb : (b+1)*bb]
				if dt == dtype.Q6_K {
					blk[208], blk[209] = 0x00, 0x2C
				} else {
					blk[0], blk[1] = 0x00, 0x2C
					blk[2], blk[3] = 0x00, 0x24
				}
			}
			if w, err = tensor.FromBytes(buf, dt, []int{E, N, K}, cpu); err != nil {
				t.Fatal(err)
			}
		} else {
			wf := fillT(t, []int{E, N, K}, 0.5, cpu)
			if w, err = quant.Quantize(wf, dt); err != nil {
				t.Fatal(err)
			}
		}
		wf, err := quant.Dequantize(w)
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range []struct {
			in *tensor.Tensor
			tw *tensor.Tensor
		}{{x, nil}, {xp, route.Weights}} {
			got, err := ops.MoEGemmQ(c.in, w, route, c.tw, topk)
			if err != nil {
				t.Fatalf("%v: %v", dt, err)
			}
			want, err := ops.MoEGemm(c.in, wf, route, c.tw, topk)
			if err != nil {
				t.Fatal(err)
			}
			a, b := f32s(t, got), f32s(t, want)
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
					t.Fatalf("%v (weighted %v) [%d]: %g, dequantized path %g", dt, c.tw != nil, i, a[i], b[i])
				}
			}
		}
	}
}

// The CPU adamw_update kernel is training.AdamW's fused step: each float32
// operation rounded in order.
func TestAdamWUpdateCPU(t *testing.T) {
	cpu := device.CPU()
	n := 1000
	mk := func(seed float64, pos bool) *tensor.Tensor {
		x := fillT(t, []int{n}, seed, cpu)
		if pos {
			x, _ = ops.Abs(x)
		}
		return x
	}
	p, g, m, v := mk(0.1, false), mk(0.2, false), mk(0.3, false), mk(0.4, true)
	p0, g0, m0, v0 := f32s(t, p), f32s(t, g), f32s(t, m), f32s(t, v)
	h := ops.AdamWHyper{Beta1: 0.9, Beta2: 0.999, OneMinusBeta1: 0.1, OneMinusBeta2: 1 - float32(0.999),
		BiasCorr1: 0.19, BiasCorr2: 0.002, Eps: 1e-8, LR: 1e-3, Decay: 1 - 1e-3*0.01, WeightDecay: true}
	done, err := ops.AdamWUpdate(p, g, m, v, &h)
	if err != nil || !done {
		t.Fatalf("AdamWUpdate on the CPU: done %v, %v", done, err)
	}
	pg, mg, vg := f32s(t, p), f32s(t, m), f32s(t, v)
	for j := range n {
		gj := g0[j]
		mj := float32(m0[j]*h.Beta1) + float32(gj*h.OneMinusBeta1)
		vj := float32(v0[j]*h.Beta2) + float32(float32(gj*gj)*h.OneMinusBeta2)
		den := float32(math.Sqrt(float64(vj/h.BiasCorr2))) + h.Eps
		step := (mj / h.BiasCorr1) / den
		pj := float32(p0[j] * h.Decay)
		pj -= float32(step * h.LR)
		if mg[j] != mj || vg[j] != vj || pg[j] != pj {
			t.Fatalf("[%d]: p %g m %g v %g, want %g %g %g", j, pg[j], mg[j], vg[j], pj, mj, vj)
		}
	}
}

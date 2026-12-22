//go:build !nowebgpu

package webgpu_test

import (
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

func TestFusedExtraWebGPURegistered(t *testing.T) {
	for _, k := range []registry.Key{
		{Op: "geglu", Dev: device.KindWebGPU, DType: dtype.F32},
		{Op: "fp8_block_gemv", Dev: device.KindWebGPU, DType: dtype.F32},
		{Op: "moe_gemm_q", Dev: device.KindWebGPU, DType: dtype.Q6_K},
	} {
		if _, err := registry.Lookup(k); err != nil {
			t.Errorf("%v: %v", k, err)
		}
	}
}

func TestGeGLUParity(t *testing.T) {
	a := mustNew(t, randF32(4*6*2*45, 501), []int{4, 6, 90}, device.CPU())
	parity1(t, "geglu", a, ops.GeGLU, 1e-5)
}

// fp8_block_gemv for M ≤ 8 (matmul_w8's gemv8) against the CPU.
func TestFP8BlockGEMVParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	M, K, N, bR, bC := 5, 96, 40, 8, 32
	rng := rand.New(rand.NewPCG(51, 52))
	codes := make([]byte, N*K)
	for i := range codes {
		c := byte(rng.Uint32())
		if c&0x7F == 0x7F {
			c ^= 1
		}
		codes[i] = c
	}
	w, err := tensor.FromBytes(codes, dtype.F8E4M3, []int{N, K}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	sv := make([]float32, (N/bR)*(K/bC))
	for i := range sv {
		sv[i] = 0.01 + 0.02*rng.Float32()
	}
	s := mustNew(t, sv, []int{N / bR, K / bC}, cpu)
	x := mustNew(t, randF32(M*K, 53), []int{M, K}, cpu)
	want, err := ops.MatMulF8Block(x, w, s, bR, bC)
	if err != nil {
		t.Fatal(err)
	}
	xg, _ := x.To(gpu)
	wg, _ := w.To(gpu)
	sg, _ := s.To(gpu)
	got, err := ops.MatMulF8Block(xg, wg, sg, bR, bC)
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "fp8_block_gemv", toCPUF32(t, want), toCPUF32(t, got), 1e-4)
}

// moe_gemm_q against the CPU kernel, per token and per pair with weights,
// for every WebGPU GGUF format.
func TestMoEGemmQParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	T, E, K, N, topk := 11, 3, 256, 20, 2
	x := mustNew(t, randF32(T*K, 61), []int{T, K}, cpu)
	xp := mustNew(t, randF32(T*topk*K, 62), []int{T * topk, K}, cpu)
	probs, err := ops.Softmax(mustNew(t, randF32(T*E, 63), []int{T, E}, cpu), -1)
	if err != nil {
		t.Fatal(err)
	}
	seed := uint32(17)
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
					blk[208], blk[209] = 0x00, 0x1C // d = 2^-8: sums of order 1, not 100
				} else {
					blk[0], blk[1] = 0x00, 0x2C
					blk[2], blk[3] = 0x00, 0x24
				}
			}
			if w, err = tensor.FromBytes(buf, dt, []int{E, N, K}, cpu); err != nil {
				t.Fatal(err)
			}
		} else {
			if w, err = quant.Quantize(mustNew(t, randF32(E*N*K, 64), []int{E, N, K}, cpu), dt); err != nil {
				t.Fatal(err)
			}
		}
		run := func(dev device.Device) ([]float32, []float32) {
			xx, _ := x.To(dev)
			xpp, _ := xp.To(dev)
			ww, _ := w.To(dev)
			pp, _ := probs.To(dev)
			route, err := ops.MoERoute(pp, topk, true)
			if err != nil {
				t.Fatal(err)
			}
			a, err := ops.MoEGemmQ(xx, ww, route, nil, topk)
			if err != nil {
				t.Fatalf("%v on %v: %v", dt, dev, err)
			}
			b, err := ops.MoEGemmQ(xpp, ww, route, route.Weights, topk)
			if err != nil {
				t.Fatalf("%v (per pair) on %v: %v", dt, dev, err)
			}
			return toCPUF32(t, a), toCPUF32(t, b)
		}
		ca, cb := run(cpu)
		ga, gb := run(gpu)
		assertClose(t, dt.String()+" per token", ca, ga, 1e-4)
		assertClose(t, dt.String()+" per pair", cb, gb, 1e-4)
	}
}

package models

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// phi2ShapeConfig is phi-2's block layout at a small width: head dim 80
// with a 32-wide partial rotary (partial_rotary_factor 0.4), no GQA,
// LayerNorm, the parallel attention + gelu_new MLP block, biases on every
// projection and on the untied LM head.
func phi2ShapeConfig() LlamaConfig {
	return LlamaConfig{
		VocabSize: 320, HiddenSize: 160, IntermediateSize: 640, NumLayers: 2,
		NumHeads: 2, NumKVHeads: 2, HeadDim: 80, MaxPosition: 512,
		RopeBase: 10000, RmsEps: 1e-5, PartialRotary: 0.4,
		LayerNorm: true, ParallelBlock: true, DenseMLP: "gelu_tanh",
		QKVBias: true, OBias: true, MLPBias: true, LMHeadBias: true,
		WeightDType: dtype.F32,
	}
}

// phiTwins builds the phi-2-shaped model on the CPU and on dev with the
// same seeded weights (rank-1 parameters near 1, matrices N(0, 0.15)).
func phiTwins(t *testing.T, dev device.Device) (*Llama, *Llama) {
	t.Helper()
	cfg := phi2ShapeConfig()
	cpu, err := NewLlama(cfg, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	gpu, err := NewLlama(cfg, dev)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(80, 32))
	pc, pg := cpu.Parameters(), gpu.Parameters()
	if len(pc) != len(pg) {
		t.Fatalf("%d CPU parameters, %d on %v", len(pc), len(pg), dev)
	}
	for i, p := range pc {
		v := make([]float32, p.NumElements())
		for j := range v {
			if p.Rank() == 1 {
				v[j] = float32(1 + 0.1*rng.NormFloat64())
			} else {
				v[j] = float32(0.15 * rng.NormFloat64())
			}
		}
		src, err := tensor.New(v, p.Shape().Dims(), device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if err := p.CopyFrom(src); err != nil {
			t.Fatal(err)
		}
		if err := pg[i].CopyFrom(src); err != nil {
			t.Fatal(err)
		}
	}
	return cpu, gpu
}

func maxRelDiff(a, b []float32) float64 {
	md, mx := 0.0, 0.0
	for i := range a {
		md = math.Max(md, math.Abs(float64(a[i]-b[i])))
		mx = math.Max(mx, math.Abs(float64(b[i])))
	}
	if math.IsNaN(md) {
		return math.Inf(1)
	}
	return md / math.Max(mx, 1e-30)
}

// TestPhi2ShapesCPUCUDAParity runs a phi-2-shaped model (head dim 80,
// rotary 32, parallel block, biases; phi-2 writes garbage on CUDA while
// its CPU output matches transformers) on the CPU and on CUDA with the
// same weights: the full prompt logits, the cached decode steps eagerly,
// and the same steps through a captured decode graph, as the engine runs
// them. Then the ops the phi path uses at phi-2's own sizes.
func TestPhi2ShapesCPUCUDAParity(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	cpu, gpu := phiTwins(t, dev)
	ids := make([]int64, 21)
	for i := range ids {
		ids[i] = int64((37*i + 11) % 320)
	}
	const tol = 1e-4
	full := func(m *Llama, d device.Device) []float32 {
		x, _ := tensor.New(ids, []int{1, len(ids)}, d)
		lg, err := m.ForwardWithCache(x, nil)
		if err != nil {
			t.Fatal(err)
		}
		h, err := kHost(lg)
		if err != nil {
			t.Fatal(err)
		}
		return h
	}
	if d := maxRelDiff(full(gpu, dev), full(cpu, device.CPU())); d > tol {
		t.Errorf("prompt logits: CUDA differs from the CPU by %.3g (relative)", d)
	} else {
		t.Logf("prompt logits: relative diff %.3g", d)
	}

	// Greedy decode through the KV cache: eager on both, then a decode graph.
	const steps = 12
	cc := NewKVCache(cpu.NumLayers())
	ce := NewKVCache(gpu.NumLayers())
	rowC := lastLogits(t, cpu, ids, cc, device.CPU())
	rowG := lastLogits(t, gpu, ids, ce, dev)
	var want []int64
	for i := range steps {
		if d := maxRelDiff(rowG, rowC); d > tol {
			t.Errorf("eager step %d: CUDA logits differ by %.3g (relative)", i, d)
		}
		next := argmaxRow(rowC)
		want = append(want, next)
		rowC = lastLogits(t, cpu, []int64{next}, cc, device.CPU())
		rowG = lastLogits(t, gpu, []int64{next}, ce, dev)
	}
	// Head dim 80 has no decode attention kernel: the step must not be
	// captured (the composed attention reads its length on the host), and
	// the engine's eager steps after the refused capture still match.
	cg := NewKVCache(gpu.NumLayers())
	next := argmaxRow(lastLogits(t, gpu, ids, cg, dev))
	g, err := NewDecodeGraph(gpu, cg, dev, len(ids)+steps+1)
	if err == nil {
		g.Close()
		t.Fatal("decode graph captured at head dim 80")
	}
	if !errors.Is(err, ErrNoGraph) {
		t.Fatalf("decode graph: %v, want ErrNoGraph", err)
	}
	var got []int64
	for range steps {
		got = append(got, next)
		next = argmaxRow(lastLogits(t, gpu, []int64{next}, cg, dev))
	}
	_ = cudart.DeviceSynchronize()
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("token %d after the refused capture: %d, CPU %d (CUDA %v, CPU %v)", i, got[i], want[i], got, want)
		}
	}
}

// A Llama whose decode attention has no kernel (head dim 80) refuses a
// decode graph; head dim 64 takes one.
func TestLlamaDecodeGraphOKHeadDim(t *testing.T) {
	cfg := phi2ShapeConfig()
	cfg.NumLayers, cfg.SkipInit = 1, true
	m, err := NewLlama(cfg, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if err := m.DecodeGraphOK(); err == nil {
		t.Error("head dim 80: DecodeGraphOK accepted a step whose attention reads its length on the host")
	}
	cfg.HiddenSize, cfg.HeadDim = 128, 64
	if m, err = NewLlama(cfg, device.CPU()); err != nil {
		t.Fatal(err)
	}
	if err := m.DecodeGraphOK(); err != nil {
		t.Errorf("head dim 64: %v", err)
	}
}

// TestPhi2OpsCPUCUDAParity checks, at phi-2's sizes (hidden 2560, 32
// heads of 80, rotary 32, MLP 10240, vocab 51200), each op of the phi
// block on CUDA against the CPU: LayerNorm over rows with a large common
// offset, the tanh GELU, a biased linear, partial RoPE, single-query
// decode attention at head dim 80 (the composed path: the kernel takes
// multiples of 32) and the parallel residual sum.
func TestPhi2OpsCPUCUDAParity(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	rng := rand.New(rand.NewPCG(2, 80))
	randT := func(scale, offset float64, dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(offset + scale*rng.NormFloat64())
		}
		x, err := tensor.New(v, dims, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	both := func(name string, tol float64, f func(on device.Device, in []*tensor.Tensor) (*tensor.Tensor, error), in ...*tensor.Tensor) {
		t.Helper()
		yc, err := f(device.CPU(), in)
		if err != nil {
			t.Fatalf("%s on the CPU: %v", name, err)
		}
		gin := make([]*tensor.Tensor, len(in))
		for i, x := range in {
			if gin[i], err = x.To(dev); err != nil {
				t.Fatal(err)
			}
		}
		yg, err := f(dev, gin)
		if err != nil {
			t.Fatalf("%s on CUDA: %v", name, err)
		}
		hc, err := kHost(yc)
		if err != nil {
			t.Fatal(err)
		}
		hg, err := kHost(yg)
		if err != nil {
			t.Fatal(err)
		}
		if len(hc) != len(hg) {
			t.Fatalf("%s: %d values on CUDA, %d on the CPU", name, len(hg), len(hc))
		}
		d := maxRelDiff(hg, hc)
		t.Logf("%s: relative diff %.3g", name, d)
		if d > tol {
			t.Errorf("%s: CUDA differs from the CPU by %.3g (relative)", name, d)
		}
	}
	const T, D, NH, HD, I, V = 9, 2560, 32, 80, 10240, 51200
	// phi-2's residual stream carries a few large channels: an offset of 50
	// with spread 5 stresses a sum-of-squares variance.
	both("layernorm", 1e-4, func(_ device.Device, in []*tensor.Tensor) (*tensor.Tensor, error) {
		return ops.LayerNorm(in[0], in[1], in[2], 1e-5)
	}, randT(5, 50, 1, T, D), randT(0.1, 1, D), randT(0.1, 0, D))
	both("gelu_tanh", 1e-5, func(_ device.Device, in []*tensor.Tensor) (*tensor.Tensor, error) {
		return ops.Gelu(in[0])
	}, randT(3, 0, T, I))
	for _, sh := range [][2]int{{D, 3 * D}, {D, I}, {I, D}, {D, V}} {
		both("linear+bias", 1e-4, func(_ device.Device, in []*tensor.Tensor) (*tensor.Tensor, error) {
			wT, err := in[1].Transpose(0, 1)
			if err != nil {
				return nil, err
			}
			y, err := ops.MatMul(in[0], wT)
			if err != nil {
				return nil, err
			}
			return ops.Add(y, in[2])
		}, randT(1, 0, T, sh[0]), randT(0.02, 0, sh[1], sh[0]), randT(0.5, 0, sh[1]))
	}
	pos := make([]int64, T)
	for i := range pos {
		pos[i] = int64(i + 3)
	}
	posT, _ := tensor.New(pos, []int{T}, device.CPU())
	both("partial rope 32 of 80", 1e-5, func(on device.Device, in []*tensor.Tensor) (*tensor.Tensor, error) {
		p, err := posT.To(on)
		if err != nil {
			return nil, err
		}
		x, err := in[0].Narrow(3, 0, 32)
		if err != nil {
			return nil, err
		}
		if x, err = x.Contiguous(); err != nil {
			return nil, err
		}
		if x, err = ops.RoPE(x, p, 10000); err != nil {
			return nil, err
		}
		pass, err := in[0].Narrow(3, 32, HD-32)
		if err != nil {
			return nil, err
		}
		return ops.Concat([]*tensor.Tensor{x, pass}, 3)
	}, randT(1, 0, 1, NH, T, HD))
	both("parallel residual", 1e-6, func(_ device.Device, in []*tensor.Tensor) (*tensor.Tensor, error) {
		s, err := ops.Add(in[1], in[2])
		if err != nil {
			return nil, err
		}
		return ops.Add(in[0], s)
	}, randT(10, 0, 1, T, D), randT(1, 0, 1, T, D), randT(1, 0, 1, T, D))
	// Decode attention: 20 cached positions in a 64-slot buffer, query at 20.
	const capacity, cached = 64, 20
	posOne, _ := tensor.New([]int64{cached}, []int{1}, device.CPU())
	both("decode attention hd 80", 1e-5, func(on device.Device, in []*tensor.Tensor) (*tensor.Tensor, error) {
		p, err := posOne.To(on)
		if err != nil {
			return nil, err
		}
		kb, err := in[1].Contiguous()
		if err != nil {
			return nil, err
		}
		vb, err := in[2].Contiguous()
		if err != nil {
			return nil, err
		}
		if err := ops.KVAppend(kb, vb, in[3], in[4], p); err != nil {
			return nil, err
		}
		return ops.DecodeAttention(in[0], kb, vb, p, 1/math.Sqrt(HD), 0)
	}, randT(1, 0, 1, NH, 1, HD), randT(1, 0, 1, NH, capacity, HD), randT(1, 0, 1, NH, capacity, HD),
		randT(1, 0, 1, NH, 1, HD), randT(1, 0, 1, NH, 1, HD))
}

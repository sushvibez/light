//go:build !nocuda && cgo

package models

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"sort"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

// TestLlamaQuantPrefillBench times a prompt prefill through a few
// Llama-2-7B-shaped layers (width 4096, MLP 11008, 32 heads of 128) with
// random Q4_K and 4-bit (g128) weights, with the quantized prefill matmuls
// on the dequantize + cuBLAS F32 route, the near-F32 tensor-core kernels
// (ops.QuantPrefillNearF32) and the F16 ones (ops.QuantPrefillF16), and
// the logits' relative RMS difference from the first.
//
//	LIGHT_QPREFILL_BENCH=1 go test ./models -run TestLlamaQuantPrefillBench -v
func TestLlamaQuantPrefillBench(t *testing.T) {
	if os.Getenv("LIGHT_QPREFILL_BENCH") == "" {
		t.Skip("set LIGHT_QPREFILL_BENCH=1")
	}
	gpu, err := device.CUDA(0)
	if err != nil {
		t.Skip(err)
	}
	defer func(v, n bool) { ops.QuantPrefillF16, ops.QuantPrefillNearF32 = v, n }(ops.QuantPrefillF16, ops.QuantPrefillNearF32)
	cfg := LlamaConfig{VocabSize: 2048, HiddenSize: 4096, IntermediateSize: 11008, NumLayers: 4, NumHeads: 32,
		NumKVHeads: 32, HeadDim: 128, MaxPosition: 4096, RopeBase: 10000, RmsEps: 1e-5, LazyLinear: true}
	rng := rand.New(rand.NewPCG(7, 8))
	for _, format := range []string{"Q4_K", "INT4 g128"} {
		m, err := NewLlama(cfg, gpu)
		if err != nil {
			t.Fatal(err)
		}
		emb := make([]float32, cfg.VocabSize*cfg.HiddenSize)
		for i := range emb {
			emb[i] = float32(rng.NormFloat64())
		}
		if m.TokenEmb.Weight, err = tensor.New(emb, []int{cfg.VocabSize, cfg.HiddenSize}, gpu); err != nil {
			t.Fatal(err)
		}
		set := func(l *nn.Linear, out, in int) {
			if format == "Q4_K" {
				if err := l.SetWeight(qprefillQ4K(t, rng, out, in, gpu)); err != nil {
					t.Fatal(err)
				}
				return
			}
			if err := l.SetInt4(qprefillInt4(t, rng, out, in, 128, gpu)); err != nil {
				t.Fatal(err)
			}
		}
		D, I := cfg.HiddenSize, cfg.IntermediateSize
		for _, b := range m.Blocks {
			for _, l := range []*nn.Linear{b.QProj, b.KProj, b.VProj, b.OProj} {
				set(l, D, D)
			}
			set(b.GateProj, I, D)
			set(b.UpProj, I, D)
			set(b.DownProj, D, I)
		}
		set(m.LMHead, cfg.VocabSize, D)
		for _, T := range []int{8, 16, 128, 512, 1024} {
			ids := make([]int64, T)
			for i := range ids {
				ids[i] = int64(rng.IntN(cfg.VocabSize))
			}
			tok, _ := tensor.New(ids, []int{1, T}, gpu)
			run := func() (*tensor.Tensor, float64) {
				var out *tensor.Tensor
				ds := make([]float64, 5)
				for i := -2; i < len(ds); i++ {
					_ = cudart.DeviceSynchronize()
					t0 := time.Now()
					y, err := m.Forward(tok)
					if err != nil {
						t.Fatal(err)
					}
					_ = cudart.DeviceSynchronize()
					if i >= 0 {
						ds[i] = time.Since(t0).Seconds()
					}
					out = y
				}
				sort.Float64s(ds)
				return out, ds[len(ds)/2]
			}
			ops.QuantPrefillF16, ops.QuantPrefillNearF32 = false, false
			ref, before := run()
			ops.QuantPrefillNearF32 = true
			near, nearT := run()
			ops.QuantPrefillF16 = true
			got, after := run()
			a, _ := ref.To(device.CPU())
			av := tensor.MustSlice[float32](a)
			diff := func(y *tensor.Tensor) float64 {
				b, _ := y.To(device.CPU())
				bv := tensor.MustSlice[float32](b)
				var num, den float64
				for i := range av {
					d := float64(bv[i] - av[i])
					num += d * d
					den += float64(av[i]) * float64(av[i])
				}
				return math.Sqrt(num / den)
			}
			t.Logf("%s, %d layers, %d tokens: dequant + cuBLAS F32 %.1f ms (%.0f tok/s); near-F32 tensor cores %.1f ms (%.0f tok/s), %.2fx, logits rel RMS diff %.2g; F16 tensor cores %.1f ms (%.0f tok/s), %.2fx, logits rel RMS diff %.2g",
				format, cfg.NumLayers, T, before*1e3, float64(T)/before, nearT*1e3, float64(T)/nearT, before/nearT, diff(near),
				after*1e3, float64(T)/after, before/after, diff(got))
		}
	}
}

// qprefillQ4K is a random (N, K) Q4_K weight with super-block scales in
// [2^-12, 2^-11), weights of order 0.05.
func qprefillQ4K(t *testing.T, rng *rand.Rand, N, K int, dev device.Device) *tensor.Tensor {
	t.Helper()
	nb := N * K / 256
	buf := make([]byte, nb*144)
	for i := range buf {
		buf[i] = byte(rng.IntN(256))
	}
	for b := range nb {
		blk := buf[b*144:]
		binary.LittleEndian.PutUint16(blk[0:2], 0x1000|uint16(rng.IntN(0x400)))
		binary.LittleEndian.PutUint16(blk[2:4], 0x1000|uint16(rng.IntN(0x400)))
	}
	w, err := tensor.FromBytes(buf, dtype.Q4_K, []int{N, K}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if w, err = w.To(dev); err != nil {
		t.Fatal(err)
	}
	return w
}

// qprefillInt4 is a random (N, K) 4-bit weight with groups of G, scales
// near 0.01 and zero points near 8.
func qprefillInt4(t *testing.T, rng *rand.Rand, N, K, G int, dev device.Device) quant.Int4 {
	t.Helper()
	codes := make([]uint32, N*K/8)
	for i := range codes {
		codes[i] = rng.Uint32()
	}
	s, z := make([]float32, N*K/G), make([]float32, N*K/G)
	for i := range s {
		s[i] = 0.005 + 0.01*rng.Float32()
		z[i] = float32(7 + rng.IntN(3))
	}
	c, err := tensor.New(codes, []int{N, K / 8}, dev)
	if err != nil {
		t.Fatal(err)
	}
	st, _ := tensor.New(s, []int{N, K / G}, dev)
	zt, _ := tensor.New(z, []int{N, K / G}, dev)
	return quant.Int4{Codes: c, Scales: st, Zeros: zt, Group: G}
}

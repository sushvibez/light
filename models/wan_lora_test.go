package models

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestWanLoRAMerge merges a lightx2v-style adapter (Wan repo names under
// diffusion_model., lora_down / lora_up / alpha) into the tiny Wan model
// and checks the weights are W + (alpha / rank) · up · down.
func TestWanLoRAMerge(t *testing.T) {
	const dir = "testdata/wan-tiny/transformer"
	rng := rand.New(rand.NewPCG(1, 2))
	randT := func(r, c int) *tensor.Tensor {
		d := make([]float32, r*c)
		for i := range d {
			d[i] = float32(rng.NormFloat64()) * 0.1
		}
		x, err := tensor.New(d, []int{r, c}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	const rank, alpha = 4, 2
	D, Fd := 24, 48
	ad := map[string]*tensor.Tensor{}
	add := func(name string, out, in int) {
		ad["diffusion_model."+name+".lora_down.weight"] = randT(rank, in)
		ad["diffusion_model."+name+".lora_up.weight"] = randT(out, rank)
		a, err := tensor.New([]int64{alpha}, []int{}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		ad["diffusion_model."+name+".alpha"] = a
	}
	add("blocks.0.self_attn.q", D, D)
	add("blocks.1.cross_attn.o", D, D)
	add("blocks.1.ffn.2", D, Fd)
	path := filepath.Join(testtmp.Dir(t), "lora.safetensors")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, ad, nil); err != nil {
		t.Fatal(err)
	}
	f.Close()

	base, err := LoadWanTransformer(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	const strength = 0.5
	m, err := LoadWanTransformerOpts(dir, device.CPU(), WanTransformerLoadOptions{LoRAs: []WanLoRA{{Path: path, Scale: strength}}})
	if err != nil {
		t.Fatal(err)
	}
	check := func(what string, w0, w1 *tensor.Tensor, name string) {
		down, up := ad["diffusion_model."+name+".lora_down.weight"], ad["diffusion_model."+name+".lora_up.weight"]
		a, b := tensor.MustSlice[float32](w0), tensor.MustSlice[float32](w1)
		dn, un := tensor.MustSlice[float32](down), tensor.MustSlice[float32](up)
		out, in := w0.Dim(0), w0.Dim(1)
		worst := 0.0
		for o := range out {
			for i := range in {
				var s float64
				for r := range rank {
					s += float64(un[o*rank+r]) * float64(dn[r*in+i])
				}
				want := float64(a[o*in+i]) + strength*alpha/rank*s
				worst = max(worst, math.Abs(want-float64(b[o*in+i])))
			}
		}
		if worst > 1e-6 {
			t.Errorf("%s: merged weight off by %.3g", what, worst)
		}
	}
	check("attn1.to_q", base.Blocks[0].Attn1.Q.W, m.Blocks[0].Attn1.Q.W, "blocks.0.self_attn.q")
	check("attn2.to_out", base.Blocks[1].Attn2.Out.W, m.Blocks[1].Attn2.Out.W, "blocks.1.cross_attn.o")
	check("ffn.net.2", base.Blocks[1].FF2.W, m.Blocks[1].FF2.W, "blocks.1.ffn.2")
	// An untouched layer stays as it was.
	a, b := tensor.MustSlice[float32](base.Blocks[0].Attn1.K.W), tensor.MustSlice[float32](m.Blocks[0].Attn1.K.W)
	for i := range a {
		if a[i] != b[i] {
			t.Fatal("attn1.to_k changed")
		}
	}
	// A key naming no weight is an error.
	ad["diffusion_model.blocks.9.self_attn.q.lora_down.weight"] = randT(rank, D)
	ad["diffusion_model.blocks.9.self_attn.q.lora_up.weight"] = randT(D, rank)
	bad := filepath.Join(testtmp.Dir(t), "bad.safetensors")
	g, _ := os.Create(bad)
	if err := safetensors.Write(g, ad, nil); err != nil {
		t.Fatal(err)
	}
	g.Close()
	if _, err := LoadWanTransformerOpts(dir, device.CPU(), WanTransformerLoadOptions{LoRAs: []WanLoRA{{Path: bad}}}); err == nil {
		t.Error("a LoRA for a missing block loaded")
	}
}

// TestWanLoRASidePath16 loads the tiny Wan model with BF16 weights and an
// adapter: the weights stay as loaded (no rounded merge), the adapted
// linears carry a side path, and their output is x (W + (alpha / rank)
// up down)ᵀ + b up to BF16 rounding.
func TestWanLoRASidePath16(t *testing.T) {
	const dir = "testdata/wan-tiny/transformer"
	rng := rand.New(rand.NewPCG(3, 4))
	randT := func(r, c int, s float64) *tensor.Tensor {
		d := make([]float32, r*c)
		for i := range d {
			d[i] = float32(rng.NormFloat64() * s)
		}
		x, err := tensor.New(d, []int{r, c}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	const rank, alpha, D = 4, 2, 24
	down, up := randT(rank, D, 0.1), randT(D, rank, 0.1)
	a, err := tensor.New([]int64{alpha}, []int{}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ad := map[string]*tensor.Tensor{
		"diffusion_model.blocks.0.self_attn.q.lora_down.weight": down,
		"diffusion_model.blocks.0.self_attn.q.lora_up.weight":   up,
		"diffusion_model.blocks.0.self_attn.q.alpha":            a,
	}
	path := filepath.Join(testtmp.Dir(t), "lora.safetensors")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, ad, nil); err != nil {
		t.Fatal(err)
	}
	f.Close()

	var base, m *WanTransformer
	if err := nn.WithWeightStorage16(dtype.BF16, func() error {
		var err error
		if base, err = LoadWanTransformer(dir, device.CPU()); err != nil {
			return err
		}
		m, err = LoadWanTransformerOpts(dir, device.CPU(), WanTransformerLoadOptions{LoRAs: []WanLoRA{{Path: path}}})
		return err
	}); err != nil {
		t.Fatal(err)
	}
	q, q0 := m.Blocks[0].Attn1.Q, base.Blocks[0].Attn1.Q
	if q.W.DType() != dtype.BF16 {
		t.Fatalf("weights are %v, want BF16 storage", q.W.DType())
	}
	if q.LoRA == nil || m.Blocks[0].Attn1.K.LoRA != nil || m.Blocks[1].Attn1.Q.LoRA != nil {
		t.Fatal("side path not on exactly the adapted linear")
	}
	w32 := func(x *tensor.Tensor) []float32 {
		c, err := ops.Cast(x, dtype.F32)
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	wq, wq0 := w32(q.W), w32(q0.W)
	for i := range wq {
		if wq[i] != wq0[i] {
			t.Fatal("the BF16 weight was changed (merged) instead of keeping a side path")
		}
	}
	const rows = 5
	x := randT(rows, D, 1)
	y, err := q.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	got := w32(y)
	xs, dn, un, bs := tensor.MustSlice[float32](x), tensor.MustSlice[float32](down), tensor.MustSlice[float32](up), w32(q0.B)
	var num, den float64
	for r := range rows {
		for o := range D {
			s := float64(bs[o])
			for i := range D {
				var dw float64
				for k := range rank {
					dw += float64(un[o*rank+k]) * float64(dn[k*D+i])
				}
				s += float64(xs[r*D+i]) * (float64(wq0[o*D+i]) + alpha/float64(rank)*dw)
			}
			e := float64(got[r*D+o]) - s
			num += e * e
			den += s * s
		}
	}
	if rel := math.Sqrt(num / den); rel > 1e-2 {
		t.Errorf("adapted output off by relative RMS %.3g", rel)
	}
}

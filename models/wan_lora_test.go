package models

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"light/device"
	"light/safetensors"
	"light/tensor"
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
	path := filepath.Join(t.TempDir(), "lora.safetensors")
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
	bad := filepath.Join(t.TempDir(), "bad.safetensors")
	g, _ := os.Create(bad)
	if err := safetensors.Write(g, ad, nil); err != nil {
		t.Fatal(err)
	}
	g.Close()
	if _, err := LoadWanTransformerOpts(dir, device.CPU(), WanTransformerLoadOptions{LoRAs: []WanLoRA{{Path: bad}}}); err == nil {
		t.Error("a LoRA for a missing block loaded")
	}
}

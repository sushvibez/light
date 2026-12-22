package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var krea2Fixture = testfix.Path("../diffusion/testdata/krea2-tiny")

func krea2Tensors(t *testing.T, name string) map[string]*tensor.Tensor {
	t.Helper()
	ts, _, err := safetensors.LoadFiles([]string{filepath.Join(krea2Fixture, name)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ts
}

// krea2Original renames diffusers' tensors to the original checkpoint's
// (turbo.safetensors), the block tables flattened.
func krea2Original(t *testing.T, ts map[string]*tensor.Tensor) map[string]*tensor.Tensor {
	t.Helper()
	top := strings.NewReplacer("img_in.", "first.", "time_embed.linear_1.", "tmlp.0.", "time_embed.linear_2.", "tmlp.2.",
		"time_mod_proj.", "tproj.1.", "txt_in.norm.weight", "txtmlp.0.scale", "txt_in.linear_1.", "txtmlp.1.",
		"txt_in.linear_2.", "txtmlp.3.", "text_fusion.", "txtfusion.", "transformer_blocks.", "blocks.",
		"final_layer.linear.", "last.linear.", "final_layer.norm.weight", "last.norm.scale",
		"final_layer.scale_shift_table", "last.modulation.lin", ".scale_shift_table", ".mod.lin",
		".attn.to_q.", ".attn.wq.", ".attn.to_k.", ".attn.wk.", ".attn.to_v.", ".attn.wv.", ".attn.to_out.0.", ".attn.wo.",
		".attn.to_gate.", ".attn.gate.", ".attn.norm_q.weight", ".attn.qknorm.qnorm.scale", ".attn.norm_k.weight", ".attn.qknorm.knorm.scale",
		".norm1.weight", ".prenorm.scale", ".norm2.weight", ".postnorm.scale", ".ff.", ".mlp.")
	out := map[string]*tensor.Tensor{}
	for k, v := range ts {
		n := top.Replace(k)
		if strings.HasSuffix(n, ".mod.lin") {
			var err error
			if v, err = v.Reshape(v.NumElements()); err != nil {
				t.Fatal(err)
			}
		}
		out["model.diffusion_model."+n] = v
	}
	return out
}

// One Krea2Transformer2DModel call on the tiny checkpoint against diffusers
// (which gets the text padded to 512 and masked), from diffusers' names and
// the original ones, resident and with streamed blocks.
func TestKrea2TransformerMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := krea2Tensors(t, "ref.safetensors")
	raw, err := os.ReadFile(filepath.Join(krea2Fixture, "pipe", "transformer", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg Krea2Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	load := func() map[string]*tensor.Tensor {
		return krea2Tensors(t, "pipe/transformer/diffusion_pytorch_model.safetensors")
	}
	for _, c := range []struct {
		name string
		hf   map[string]*tensor.Tensor
		o    Krea2TransformerLoadOptions
		ff   int
	}{
		{"diffusers names", load(), Krea2TransformerLoadOptions{}, krea2FFTokens},
		{"original names", krea2Original(t, load()), Krea2TransformerLoadOptions{}, krea2FFTokens},
		{"original names, streamed", krea2Original(t, load()), Krea2TransformerLoadOptions{Stream: true}, krea2FFTokens},
		{"SwiGLU in pieces", load(), Krea2TransformerLoadOptions{}, 5},
	} {
		defer func(n int) { krea2FFTokens = n }(krea2FFTokens)
		krea2FFTokens = c.ff
		m, err := newKrea2Transformer(cfg, c.hf, device.CPU(), c.o)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		ctx, err := m.TextContext(ref["states"])
		if err != nil {
			t.Fatal(err)
		}
		// At time 0.7 the sinusoids of up to 700 rad carry the last bit of
		// each side's F32 exp (1e-5 to 5e-5, as far from the exact values);
		// at 0 they are exact.
		for _, r := range []struct {
			name string
			t    float32
			tol  float32
		}{{"dit.out0", 0, 1e-5}, {"dit.out", 0.7, 1e-4}} {
			out, err := m.Forward(ref["dit.x"], ctx, r.t, 4, 3)
			if err != nil {
				t.Fatal(err)
			}
			got, want := tensor.MustSlice[float32](out), tensor.MustSlice[float32](ref[r.name])
			if len(got) != len(want) {
				t.Fatalf("%d values, want %d", len(got), len(want))
			}
			var d, top float32
			for i := range got {
				d, top = max(d, got[i]-want[i], want[i]-got[i]), max(top, want[i], -want[i])
			}
			t.Logf("%s, time %g: max diff %.3g (largest value %.3g)", c.name, r.t, d, top)
			if d > r.tol {
				t.Errorf("%s, time %g: differs by %.3g", c.name, r.t, d)
			}
		}
	}
}

// Every tensor the loader needs is asked for: without any one of them it
// fails, naming it.
func TestKrea2MissingTensor(t *testing.T) {
	testfix.Need(t)
	var cfg Krea2Config
	raw, err := os.ReadFile(filepath.Join(krea2Fixture, "pipe", "transformer", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	all := krea2Tensors(t, "pipe/transformer/diffusion_pytorch_model.safetensors")
	for k := range all {
		if k == "img_in.weight" {
			continue // its absence means the original names
		}
		hf := map[string]*tensor.Tensor{}
		for n, v := range all {
			if n != k {
				hf[n] = v
			}
		}
		if _, err := newKrea2Transformer(cfg, hf, device.CPU(), Krea2TransformerLoadOptions{}); err == nil || !strings.Contains(err.Error(), k) {
			t.Errorf("without %s: %v", k, err)
		}
	}
}

// Krea 2 LoRA names: every module of the PEFT file is reached under its
// diffusers, original and kohya spelling; a key that is no transformer LoRA
// weight and a module the model lacks are errors.
func TestKrea2LoRANames(t *testing.T) {
	testfix.Need(t)
	peft := krea2Tensors(t, "lora.peft.safetensors")
	a, b := ".lora_A.weight", ".lora_B.weight"
	orig := krea2Original(t, func() map[string]*tensor.Tensor {
		m := map[string]*tensor.Tensor{}
		for k, v := range peft {
			m[strings.TrimPrefix(k, "transformer.")] = v
		}
		return m
	}())
	base := map[string]*tensor.Tensor{}
	kohya, kohyaOrig := map[string]*tensor.Tensor{}, map[string]*tensor.Tensor{}
	spell := func(k string) string {
		k = strings.NewReplacer(a, "|.lora_down.weight", b, "|.lora_up.weight").Replace(k)
		mod, part, _ := strings.Cut(k, "|")
		return "lora_unet_" + strings.ReplaceAll(mod, ".", "_") + part
	}
	for k, v := range orig {
		k = strings.TrimPrefix(k, "model.diffusion_model.")
		base["base_model.model.diffusion_model."+k] = v
		kohyaOrig[spell(k)] = v
	}
	for k, v := range peft {
		kohya[spell(strings.TrimPrefix(k, "transformer."))] = v
	}
	want, err := ParseKrea2LoRA(peft, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(want.Modules) != len(peft)/2 {
		t.Fatalf("%d modules from %d tensors", len(want.Modules), len(peft))
	}
	for name, ts := range map[string]map[string]*tensor.Tensor{"original": orig, "base_model.model": base, "kohya": kohya, "kohya, original": kohyaOrig} {
		got, err := ParseKrea2LoRA(ts, nil)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		for mod, w := range want.Modules {
			if g := got.Modules[mod]; g == nil || g.A != w.A || g.B != w.B {
				t.Errorf("%s: module %s: %v", name, mod, g)
			}
		}
		if len(got.Modules) != len(want.Modules) {
			t.Errorf("%s: %d modules, want %d", name, len(got.Modules), len(want.Modules))
		}
	}

	m, err := LoadKrea2Transformer(filepath.Join(krea2Fixture, "pipe", "transformer"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ms, err := LoadKrea2TransformerOpts(filepath.Join(krea2Fixture, "pipe", "transformer"), device.CPU(), Krea2TransformerLoadOptions{Stream: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"transformer.transformer_blocks.0.attn.norm_q", "diffusion_model.blocks.0.attn.qkv", "transformer.unknown",
		"lora_te1_text_model_encoder_layers_0_mlp_fc1", "diffusion_model.blocks.0.attn.wq.extra", "transformer.transformer_blocks.2.ff.up"} {
		ts := map[string]*tensor.Tensor{}
		for k, v := range peft {
			ts[k] = v
		}
		ts[key+a], ts[key+b] = peft["transformer.img_in"+a], peft["transformer.img_in"+b]
		ad, err := ParseKrea2LoRA(ts, nil)
		if err != nil {
			continue
		}
		for _, m := range []*Krea2Transformer{m, ms} {
			if err := m.ApplyLoRA(ad, 1); err == nil {
				t.Errorf("a LoRA with %s was accepted (streamed %v)", key, m.Streamed())
			}
			for n, l := range m.residentLinears() {
				if l.LoRA != nil {
					t.Fatalf("%s kept an adapter of a refused file", n)
				}
			}
		}
	}
	extra := map[string]*tensor.Tensor{"transformer.img_in.something": peft["transformer.img_in"+a]}
	for k, v := range peft {
		extra[k] = v
	}
	if _, err := ParseKrea2LoRA(extra, nil); err == nil || !strings.Contains(err.Error(), "something") {
		t.Errorf("an unknown key: %v", err)
	}
}

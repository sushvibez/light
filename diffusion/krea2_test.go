package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// krea2Ref is scripts/verify/ref_krea2.py's output.
type krea2Ref struct {
	Prompt    string  `json:"prompt"`
	Negative  string  `json:"negative"`
	Height    int     `json:"height"`
	Width     int     `json:"width"`
	FP8       int     `json:"fp8_weights"`
	Modules   int     `json:"lora_modules"`
	LoraScale float32 `json:"lora_scale"`
	t         map[string]*tensor.Tensor
}

var krea2Dir = testfix.Path("testdata/krea2-tiny")

func loadKrea2Ref(t *testing.T) *krea2Ref {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(krea2Dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := &krea2Ref{}
	if err := json.Unmarshal(raw, r); err != nil {
		t.Fatal(err)
	}
	if r.t, _, err = safetensors.LoadFiles([]string{filepath.Join(krea2Dir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *krea2Ref) f32(t *testing.T, name string) []float32 {
	t.Helper()
	if r.t[name] == nil {
		t.Fatalf("no reference %q", name)
	}
	return tensor.MustSlice[float32](r.t[name])
}

// run generates the reference's prompt from its noise and returns the final
// latents and the result.
func (r *krea2Ref) run(t *testing.T, p *Krea2, steps int, guidance float32) (*tensor.Tensor, *Krea2Result) {
	t.Helper()
	lat, err := r.t["latents"].To(p.Dev)
	if err != nil {
		t.Fatal(err)
	}
	var last *tensor.Tensor
	n := 0
	res, err := p.Generate(Krea2Options{Prompt: r.Prompt, NegativePrompt: r.Negative, Width: r.Width, Height: r.Height,
		Steps: steps, Guidance: guidance, Latents: lat, OnStep: func(i int, x, v *tensor.Tensor) {
			if i != n || v == nil {
				t.Errorf("OnStep %d, call %d", i, n)
			}
			last, n = x, n+1
		}})
	if err != nil {
		t.Fatal(err)
	}
	return last, res
}

func (r *krea2Ref) check(t *testing.T, what, name string, x *tensor.Tensor, res *Krea2Result, tolX, tolImg float64) {
	t.Helper()
	dx := imageMaxDiff(t, x, r.f32(t, name+".x"))
	di := imageMaxDiff(t, res.Image, r.f32(t, name+".image"))
	t.Logf("%s: %s: final latents max diff %.3g, image %.3g", what, name, dx, di)
	if dx > tolX || di > tolImg {
		t.Errorf("%s: %s differs from diffusers: latents %.3g, image %.3g", what, name, dx, di)
	}
}

// krea2Raw copies the fixture with is_distilled false.
func krea2Raw(t *testing.T) string {
	t.Helper()
	dir := testtmp.Dir(t)
	if err := os.CopyFS(dir, os.DirFS(filepath.Join(krea2Dir, "pipe"))); err != nil {
		t.Fatal(err)
	}
	f := filepath.Join(dir, "model_index.json")
	raw, err := os.ReadFile(f)
	if err != nil {
		t.Fatal(err)
	}
	s := strings.Replace(string(raw), `"is_distilled": true`, `"is_distilled": false`, 1)
	if s == string(raw) {
		t.Fatal("the fixture is not distilled")
	}
	if err := os.WriteFile(f, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// Krea2Pipeline on a tiny pipeline (Qwen3VLModel encoder, Krea 2 DiT with
// grouped key / value heads, Qwen-Image VAE) against diffusers, which pads
// and masks the prompt: tokens, text states, schedules, final latents and
// images for the distilled checkpoint (with and without guidance) and the
// undistilled one, in every way the models can be held.
func TestKrea2PipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	r := loadKrea2Ref(t)
	raw := krea2Raw(t)
	for _, dev := range fp8PipeDevices() {
		tolX, tolI := 1e-4, 4e-5
		if device.IsCUDA(dev) {
			tolX, tolI = 8e-2, 3e-2 // BF16 compute under Storage16: diffusers' own drifts 0.12 and 0.066 here
		}
		for _, c := range []struct {
			name string
			o    Krea2LoadOptions
		}{
			{"f32", Krea2LoadOptions{}},
			{"bf16 storage", Krea2LoadOptions{Storage16: true}},
			{"in turn", Krea2LoadOptions{Sequential: true}},
			{"host cache", Krea2LoadOptions{HostCache: true, Storage16: true}},
			{"streamed encoder", Krea2LoadOptions{StreamEncoder: true, Storage16: true}},
			{"streamed blocks", Krea2LoadOptions{StreamBlocks: true, Sequential: true}},
			{"streamed blocks bf16", Krea2LoadOptions{StreamBlocks: true, Storage16: true, StreamSlots: 1}},
		} {
			t.Run(fmt.Sprintf("%v/%s", dev, c.name), func(t *testing.T) {
				p, err := LoadKrea2(filepath.Join(krea2Dir, "pipe"), dev, c.o)
				if err != nil {
					t.Fatal(err)
				}
				ref, refCFG := "turbo", "turbo_cfg"
				if c.o.Storage16 { // the weights outside the blocks are F32 in the checkpoint
					ref, refCFG = "bf16", "bf16_cfg"
				}
				x, res := r.run(t, p, 4, 0)
				if want := tensor.MustSlice[int64](r.t["ids"]); !slices.Equal(res.IDs, want) {
					t.Fatalf("ids %v, want %v", res.IDs, want)
				}
				if d := imageMaxDiff(t, res.PromptStates, r.f32(t, "states")); d > 5e-5 {
					t.Errorf("text states differ by %.3g", d)
				} else {
					t.Logf("text states: max diff %.3g over %v", d, res.PromptStates.Shape())
				}
				sg, _ := tensor.New(res.Sigmas, []int{len(res.Sigmas)}, device.CPU())
				if d := imageMaxDiff(t, sg, r.f32(t, "turbo.sigmas")); d > 2e-7 {
					t.Errorf("sigmas differ by %.3g", d)
				}
				r.check(t, c.name, ref, x, res, tolX, tolI)
				x, res = r.run(t, p, 4, 2)
				r.check(t, c.name, refCFG, x, res, tolX, tolI)
			})
		}
		t.Run(fmt.Sprintf("%v/raw", dev), func(t *testing.T) {
			p, err := LoadKrea2(raw, dev, Krea2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			neg := r.Negative
			r.Negative = "" // the reference ran without a negative prompt
			defer func() { r.Negative = neg }()
			x, res := r.run(t, p, 3, 0) // 0: the default, 4.5
			sg, _ := tensor.New(res.Sigmas, []int{len(res.Sigmas)}, device.CPU())
			if d := imageMaxDiff(t, sg, r.f32(t, "raw.sigmas")); d > 2e-7 {
				t.Errorf("sigmas differ by %.3g", d)
			}
			r.check(t, "f32", "raw", x, res, 2*tolX, 2*tolI) // guidance 4.5 amplifies the rounding
			if p.DefaultSteps() != 28 {
				t.Errorf("default steps %d, want 28", p.DefaultSteps())
			}
		})
	}
}

// `light convert`'s FP8 folder of the tiny transformer against diffusers on
// the same scaled E4M3 values, kept at 8 bits (resident, in turn, blocks
// streamed) and widened at load; with the FP8 text encoder beside it.
func TestKrea2PipelineTinyFP8(t *testing.T) {
	testfix.Need(t)
	r := loadKrea2Ref(t)
	src, out := filepath.Join(krea2Dir, "pipe"), testtmp.Dir(t)
	tr, te := filepath.Join(out, "tr"), filepath.Join(out, "te")
	res, err := convert.FP8(convert.Options{Source: src, Component: convert.Transformer, Out: tr})
	if err != nil {
		t.Fatal(err)
	}
	if !res.Scaled {
		t.Error("the Krea 2 transformer is cast without scales")
	}
	if _, err := convert.FP8(convert.Options{Source: src, Component: convert.TextEncoder, Out: te}); err != nil {
		t.Fatal(err)
	}
	ts, _, err := safetensors.LoadFiles([]string{filepath.Join(tr, "diffusion_pytorch_model.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for k, v := range ts {
		if v.DType() == dtype.F8E4M3 {
			n++
			if !strings.Contains(k, "_blocks.") {
				t.Errorf("%s cast to FP8", k)
			}
		}
	}
	if n != r.FP8 {
		t.Errorf("%d FP8 weights, want %d", n, r.FP8)
	}
	for _, dev := range fp8PipeDevices() {
		tolX, tolI := 1e-4, 4e-5
		if device.IsCUDA(dev) {
			tolX, tolI = 8e-2, 3e-2
		}
		for _, c := range []struct {
			name string
			o    Krea2LoadOptions
		}{
			{"kept", Krea2LoadOptions{KeepFP8: true}},
			{"kept, bf16 storage, in turn", Krea2LoadOptions{KeepFP8: true, Storage16: true, Sequential: true}},
			{"kept, streamed blocks", Krea2LoadOptions{KeepFP8: true, Storage16: true, StreamBlocks: true}},
			{"widened to f32", Krea2LoadOptions{}},
		} {
			t.Run(fmt.Sprintf("%v/%s", dev, c.name), func(t *testing.T) {
				c.o.Components = map[string]string{"transformer": tr}
				p, err := LoadKrea2(src, dev, c.o)
				if err != nil {
					t.Fatal(err)
				}
				if c.o.KeepFP8 && p.Transformer != nil && !c.o.StreamBlocks {
					if l := p.Transformer.Blocks[0].Up; l.W.DType() != dtype.F8E4M3 || l.WScale == 0 {
						t.Errorf("block weight %v (scale %g), want F8E4M3 kept", l.W.DType(), l.WScale)
					}
				}
				x, res := r.run(t, p, 4, 0)
				ref := "fp8"
				if c.o.Storage16 {
					ref = "fp8_bf16"
				}
				r.check(t, c.name, ref, x, res, tolX, tolI)
			})
		}
		t.Run(fmt.Sprintf("%v/fp8 encoder", dev), func(t *testing.T) {
			var first []float32
			for _, stream := range []bool{false, true} {
				p, err := LoadKrea2(src, dev, Krea2LoadOptions{KeepFP8: true, Storage16: true, StreamEncoder: stream,
					Components: map[string]string{"transformer": tr, "text_encoder": te}})
				if err != nil {
					t.Fatal(err)
				}
				_, res := r.run(t, p, 4, 0)
				if d := imageMaxDiff(t, res.PromptStates, r.f32(t, "states")); d == 0 || d > 0.5 {
					t.Errorf("text states move by %.3g under an FP8 encoder", d)
				}
				img := tensor.MustSlice[float32](res.Image)
				if first == nil {
					first = img
				} else if !slices.Equal(img, first) {
					t.Error("the streamed FP8 encoder gives another image")
				}
			}
		})
	}
}

// LoRAs in diffusers' and the original names against diffusers'
// load_lora_weights at 0.7, over every linear of the transformer, resident
// and with streamed blocks; a session swaps them.
func TestKrea2PipelineTinyLoRA(t *testing.T) {
	testfix.Need(t)
	r := loadKrea2Ref(t)
	lora := func(c string) []FluxLoRA {
		return []FluxLoRA{{Path: filepath.Join(krea2Dir, "lora."+c+".safetensors"), Scale: r.LoraScale}}
	}
	for _, dev := range fp8PipeDevices() {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%v/stream=%v", dev, stream), func(t *testing.T) {
				p, err := LoadKrea2(filepath.Join(krea2Dir, "pipe"), dev, Krea2LoadOptions{StreamBlocks: stream, Loras: lora("peft")})
				if err != nil {
					t.Fatal(err)
				}
				if n := len(p.loras[0].Modules); n != r.Modules {
					t.Errorf("%d LoRA modules, want %d", n, r.Modules)
				}
				for _, c := range []string{"lora.peft", "lora.orig", "turbo"} {
					ls := []FluxLoRA(nil)
					if s, ok := strings.CutPrefix(c, "lora."); ok {
						ls = lora(s)
					}
					if c != "lora.peft" {
						if err := p.SetLoras(ls); err != nil {
							t.Fatal(err)
						}
					}
					x, res := r.run(t, p, 4, 0)
					r.check(t, "lora", c, x, res, 1e-4, 4e-5)
				}
			})
		}
	}
}

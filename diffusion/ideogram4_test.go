package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var ideogram4Dir = testfix.Path("testdata/ideogram4-tiny")

// ideogram4Run is one generation of scripts/verify/ref_ideogram4.py.
type ideogram4Run struct {
	Height   int       `json:"height"`
	Width    int       `json:"width"`
	Steps    int       `json:"steps"`
	Schedule []float32 `json:"guidance_schedule"`
	Guidance float32   `json:"guidance"`
}

type ideogram4Ref struct {
	Prompt string       `json:"prompt"`
	MaxLen int          `json:"max_sequence_length"`
	A      ideogram4Run `json:"a"`
	B      ideogram4Run `json:"b"`
	t      map[string]*tensor.Tensor
}

func loadIdeogram4Ref(t *testing.T) *ideogram4Ref {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(ideogram4Dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := &ideogram4Ref{}
	if err := json.Unmarshal(raw, r); err != nil {
		t.Fatal(err)
	}
	if r.t, _, err = safetensors.LoadFiles([]string{filepath.Join(ideogram4Dir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *ideogram4Ref) f32(t *testing.T, name string) []float32 {
	t.Helper()
	if r.t[name] == nil {
		t.Fatalf("no reference %q", name)
	}
	return tensor.MustSlice[float32](r.t[name])
}

// rel is max |got − want| over max |want|.
func (r *ideogram4Ref) rel(t *testing.T, got *tensor.Tensor, name string) float64 {
	t.Helper()
	want := r.f32(t, name)
	if got.DType() != dtype.F32 {
		t.Fatalf("%s: Light gives %v", name, got.DType())
	}
	m := 0.0
	for _, v := range want {
		m = math.Max(m, math.Abs(float64(v)))
	}
	return imageMaxDiff(t, got, want) / math.Max(m, 1e-30)
}

// run generates run (a, b or fp8: its noise, size, steps and guidance) and
// checks the latents after every step and the image against the reference
// to tol (relative to the largest value).
func (r *ideogram4Ref) run(t *testing.T, p *Ideogram4, name string, c ideogram4Run, tol float64) *Ideogram4Result {
	t.Helper()
	lat, err := r.t[name+".noise"].To(p.Dev)
	if err != nil {
		t.Fatal(err)
	}
	var xs []*tensor.Tensor
	res, err := p.Generate(Ideogram4Options{Prompt: r.Prompt, Width: c.Width, Height: c.Height, Steps: c.Steps, Guidance: c.Guidance,
		GuidanceSchedule: c.Schedule, MaxSeqLen: r.MaxLen, Latents: lat, OnStep: func(i int, x, v *tensor.Tensor) {
			if i != len(xs) || v == nil {
				t.Errorf("OnStep %d, call %d", i, len(xs))
			}
			c, err := x.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			xs = append(xs, c)
		}})
	if err != nil {
		t.Fatal(err)
	}
	if len(xs) != c.Steps {
		t.Fatalf("%d steps seen, want %d", len(xs), c.Steps)
	}
	sg, _ := tensor.New(res.Sigmas, []int{len(res.Sigmas)}, device.CPU())
	if d := imageMaxDiff(t, sg, r.f32(t, name+".sigmas")); d > 1e-6 {
		t.Errorf("%s: sigmas %v differ by %.3g from %v", name, res.Sigmas, d, r.f32(t, name+".sigmas"))
	}
	worst := 0.0
	for i, x := range xs {
		d := r.rel(t, x, fmt.Sprintf("%s.step%d", name, i))
		worst = max(worst, d)
		if d > tol {
			t.Errorf("%s: latents after step %d differ by %.3g (relative)", name, i, d)
		}
	}
	di := r.rel(t, res.Image, name+".image")
	t.Logf("%s: latents worst relative diff %.3g, image %.3g", name, worst, di)
	if di > tol {
		t.Errorf("%s: image differs by %.3g (relative)", name, di)
	}
	return res
}

// Ideogram4Pipeline on a tiny pipeline (36-layer Qwen3VLModel encoder with
// the release's 13 taps, two Ideogram 4 DiTs, FLUX.2 VAE) against
// diffusers, which pads and masks the prompt: tokens, text features, the
// two transformers' outputs, schedules, the latents after every step and
// the images, for a guidance schedule and a constant guidance, in every
// way the models can be held.
func TestIdeogram4PipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	r := loadIdeogram4Ref(t)
	for _, dev := range fp8PipeDevices() {
		tol := 1e-4
		if device.IsCUDA(dev) {
			tol = 5e-2 // BF16 compute under Storage16
		}
		for _, c := range []struct {
			name string
			o    Ideogram4LoadOptions
		}{
			{"f32", Ideogram4LoadOptions{}},
			{"bf16 storage", Ideogram4LoadOptions{Storage16: true}},
			{"in turn", Ideogram4LoadOptions{Sequential: true}},
			{"streamed blocks", Ideogram4LoadOptions{StreamBlocks: true, Storage16: true, StreamSlots: 1}},
		} {
			t.Run(fmt.Sprintf("%v/%s", dev, c.name), func(t *testing.T) {
				p, err := LoadIdeogram4(filepath.Join(ideogram4Dir, "pipe"), dev, c.o)
				if err != nil {
					t.Fatal(err)
				}
				res := r.run(t, p, "a", r.A, tol)
				if want := tensor.MustSlice[int64](r.t["ids"]); !slices.Equal(res.IDs, want) {
					t.Fatalf("ids %v, want %v", res.IDs, want)
				}
				if d := r.rel(t, res.TextFeatures, "features"); d > tol {
					t.Errorf("text features differ by %.3g (relative)", d)
				} else {
					t.Logf("text features: relative diff %.3g over %v", d, res.TextFeatures.Shape())
				}
				if !slices.Equal(res.Guidance, r.A.Schedule) {
					t.Errorf("guidance %v, want %v", res.Guidance, r.A.Schedule)
				}
				r.run(t, p, "b", r.B, tol)

				// The two transformers alone, on the first step's inputs.
				if p.Transformer == nil {
					if err := p.loadTransformers(); err != nil {
						t.Fatal(err)
					}
				}
				x, err := r.t["a.noise"].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				f, err := r.t["features"].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				text, err := p.Transformer.TextTokens(f)
				if err != nil {
					t.Fatal(err)
				}
				tm := r.f32(t, "dit.t")[0]
				h, w := r.A.Height/4, r.A.Width/4
				cond, err := p.Transformer.Forward(x, text, tm, h, w)
				if err != nil {
					t.Fatal(err)
				}
				uncond, err := p.Uncond.Forward(x, nil, tm, h, w)
				if err != nil {
					t.Fatal(err)
				}
				for _, o := range []struct {
					name string
					got  *tensor.Tensor
				}{{"dit.cond", cond}, {"dit.uncond", uncond}} {
					if d := r.rel(t, o.got, o.name); d > tol {
						t.Errorf("%s differs by %.3g (relative)", o.name, d)
					} else {
						t.Logf("%s: relative diff %.3g", o.name, d)
					}
				}
			})
		}
	}
}

// makeIdeogram4ReleaseFP8 writes the ComfyUI-layout transformer folder src
// in ideogram-ai/ideogram-4-fp8's own layout: no "diffusion_model." prefix,
// no comfy_quant, and a per-row F32 weight_scale (rows) for every FP8
// weight. The dequantized weights stay the same: in the first third of each
// weight's rows (q of a fused qkv) every row whose codes fit doubles them
// and halves its scale, exactly, so a scale applied to the wrong rows or
// split wrongly shows.
func makeIdeogram4ReleaseFP8(t *testing.T, src string) string {
	t.Helper()
	cpu := device.CPU()
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(src, "diffusion_pytorch_model.safetensors")}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]*tensor.Tensor{}
	qkvDoubled := 0
	for k, w := range hf {
		n := strings.TrimPrefix(k, "diffusion_model.")
		if strings.HasSuffix(n, ".comfy_quant") || strings.HasSuffix(n, ".weight_scale") || n == "scaled_fp8" {
			continue
		}
		if w.DType() != dtype.F8E4M3 || w.Rank() != 2 {
			if out[n], err = w.Contiguous(); err != nil {
				t.Fatal(err)
			}
			continue
		}
		s32, err := ops.Cast(hf[strings.TrimSuffix(k, ".weight")+".weight_scale"], dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		if s32, err = s32.Contiguous(); err != nil {
			t.Fatal(err)
		}
		s := tensor.MustSlice[float32](s32)[0]
		c, err := w.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		rows, cols := w.Dim(0), w.Dim(1)
		codes := slices.Clone(c.Storage().CPUBytes()[:rows*cols])
		scale := make([]float32, rows)
		doubled := 0
		for i := range rows {
			scale[i] = s
			row := codes[i*cols : (i+1)*cols]
			fits := i < rows/3
			for _, b := range row {
				fits = fits && math.Abs(float64(dtype.Float8(b).ToF32())) <= 224
			}
			if !fits {
				continue
			}
			for j, b := range row {
				row[j] = byte(dtype.F8FromF32(2 * dtype.Float8(b).ToF32()))
			}
			scale[i], doubled = s/2, doubled+1
		}
		if strings.Contains(n, ".attention.qkv.") {
			qkvDoubled += doubled
		}
		if out[n], err = tensor.FromBytes(codes, dtype.F8E4M3, []int{rows, cols}, cpu); err != nil {
			t.Fatal(err)
		}
		if out[strings.TrimSuffix(n, ".weight")+".weight_scale"], err = tensor.New(scale, []int{rows}, cpu); err != nil {
			t.Fatal(err)
		}
	}
	if qkvDoubled == 0 {
		t.Fatalf("%s: no q row could take a second scale", src)
	}
	dir := testtmp.Dir(t)
	f, err := os.Create(filepath.Join(dir, "diffusion_pytorch_model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, out, map[string]string{"format": "pt"}); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// The scaled FP8 layouts for both transformers, kept at 8 bits (resident
// and streamed) and widened at load, against diffusers on the dequantized
// weights: ComfyUI's (Comfy-Org/Ideogram-4: attention.qkv fused,
// attention.o, per-tensor weight_scale, comfy_quant) and the release's
// (ideogram-ai/ideogram-4-fp8: the same without the prefix and comfy_quant,
// per-row scales).
func TestIdeogram4PipelineTinyComfyFP8(t *testing.T) {
	testfix.Need(t)
	r := loadIdeogram4Ref(t)
	cond, uncond := filepath.Join(ideogram4Dir, "comfy-cond"), filepath.Join(ideogram4Dir, "comfy-uncond")
	layouts := []struct {
		name string
		comp map[string]string
	}{
		{"comfy", map[string]string{"transformer": cond, "unconditional_transformer": uncond}},
		{"release", map[string]string{"transformer": makeIdeogram4ReleaseFP8(t, cond),
			"unconditional_transformer": makeIdeogram4ReleaseFP8(t, uncond)}},
	}
	for _, dev := range fp8PipeDevices() {
		tol := 1e-4
		if device.IsCUDA(dev) {
			tol = 5e-2
		}
		for _, c := range []struct {
			name string
			o    Ideogram4LoadOptions
		}{
			{"kept", Ideogram4LoadOptions{KeepFP8: true}},
			{"kept, bf16 storage, streamed", Ideogram4LoadOptions{KeepFP8: true, Storage16: true, StreamBlocks: true}},
			{"widened to f32", Ideogram4LoadOptions{}},
		} {
			for _, lay := range layouts {
				t.Run(fmt.Sprintf("%v/%s/%s", dev, lay.name, c.name), func(t *testing.T) {
					c.o.Components = lay.comp
					p, err := LoadIdeogram4(filepath.Join(ideogram4Dir, "pipe"), dev, c.o)
					if err != nil {
						t.Fatal(err)
					}
					if c.o.KeepFP8 && !c.o.StreamBlocks {
						l := p.Transformer.Blocks[0].Q
						perRow := l.WBlockScale != nil
						if l.W.DType() != dtype.F8E4M3 || (l.WScale == 0 && !perRow) || perRow != (lay.name == "release") {
							t.Errorf("block weight %v (scale %g, per row %v), want F8E4M3 kept", l.W.DType(), l.WScale, perRow)
						}
					}
					r.run(t, p, "fp8", r.A, tol)
				})
			}
		}
	}
}

// The logit-normal schedule at the release's defaults (48 steps, 2048²):
// decreasing from just under 1, inside the clamp, and the default guidance
// 7 then 3 for the last three steps.
func TestIdeogram4ScheduleDefaults(t *testing.T) {
	s := Ideogram4Sigmas(48, 2048, 2048, 0, 1.5)
	if len(s) != 48 {
		t.Fatalf("%d sigmas", len(s))
	}
	if want := 1 - 1/(1+math.Exp(9)); math.Abs(s[0]-want) > 1e-12 {
		t.Errorf("first sigma %v, want %v", s[0], want)
	}
	for i := 1; i < len(s); i++ {
		if !(s[i] < s[i-1]) || s[i] <= 0 {
			t.Fatalf("sigmas not decreasing in (0, 1): %v", s)
		}
	}
	g, err := ideogram4GuidanceSchedule(Ideogram4Options{Steps: 48})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range g {
		if want := float32(7); (i < 45 && v != want) || (i >= 45 && v != 3) {
			t.Fatalf("guidance %v", g)
		}
	}
}

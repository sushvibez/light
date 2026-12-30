package diffusion

import (
	"encoding/json"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestHunyuanVideo15RealMatchesDiffusers replays
// scripts/verify/ref_hunyuanvideo15_real.py (diffusers' HunyuanVideo 1.5
// pipelines on the real weights, BF16, with an F32 yardstick) with Light on
// CUDA: LIGHT_HV15_MODEL is the pipeline folder, LIGHT_HV15_REF the script's
// output folder; LIGHT_HV15_VAE and LIGHT_HV15_TEXT name the vae and text
// encoder folders when they come from another variant. The weights'
// licence does not cover the EU, the UK or South Korea.
//
// Light encodes the prompt (and image) itself and starts from the
// reference's noise. Default: BF16 storage, compared with the BF16 run.
// LIGHT_HV15_F32=1: F32 weights, compared with the F32 yardstick.
// LIGHT_HV15_FORCE=1: each step starts from the reference's latents
// (teacher forcing); the step's update x_{i+1} - x_i is compared (with F32,
// against diffusers' F32 step on the same latents). Light's frames are
// written to LIGHT_HV15_REF/light[_f32][_forced].mp4.
func TestHunyuanVideo15RealMatchesDiffusers(t *testing.T) {
	modelDir, refDir := os.Getenv("LIGHT_HV15_MODEL"), os.Getenv("LIGHT_HV15_REF")
	if modelDir == "" || refDir == "" {
		t.Skip("set LIGHT_HV15_MODEL and LIGHT_HV15_REF")
	}
	dev := device.CPU() // LIGHT_HV15_CPU=1: a dry run of the harness on small parts
	if os.Getenv("LIGHT_HV15_CPU") != "1" {
		if !device.CUDAAvailable() {
			t.Skip("needs CUDA")
		}
		var err error
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	f32, force := os.Getenv("LIGHT_HV15_F32") == "1", os.Getenv("LIGHT_HV15_FORCE") == "1"
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Prompt   string `json:"prompt"`
		Image    string `json:"image"`
		W        int    `json:"width"`
		H        int    `json:"height"`
		Frames   int    `json:"frames"`
		Steps    int    `json:"steps"`
		F32Steps []int  `json:"f32_steps"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f := func(n string) []float32 {
		x, ok := ref[n]
		if !ok {
			t.Fatalf("no %s in the reference", n)
		}
		x, err := toF32(x)
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](x)
	}
	relRMS := func(got, want []float32) float64 {
		var num, den float64
		for i := range want {
			d := float64(got[i]) - float64(want[i])
			num += d * d
			den += float64(want[i]) * float64(want[i])
		}
		return math.Sqrt(num / max(den, 1e-30))
	}
	rel := func(what string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Errorf("%s: %d values, want %d", what, len(got), len(want))
			return
		}
		r := relRMS(got, want)
		t.Logf("%s: relative RMS %.3g", what, r)
		if r > tol {
			t.Errorf("%s differs (relative RMS %.3g > %.3g)", what, r, tol)
		}
	}
	comp := map[string]string{}
	if v := os.Getenv("LIGHT_HV15_VAE"); v != "" {
		comp["vae"] = v
	}
	if v := os.Getenv("LIGHT_HV15_TEXT"); v != "" {
		for _, s := range []string{"text_encoder", "tokenizer", "text_encoder_2", "tokenizer_2"} {
			comp[s] = filepath.Join(v, s)
		}
	}
	start := time.Now()
	p, err := LoadHunyuanVideo15(modelDir, dev, HunyuanVideo15LoadOptions{Storage16: !f32, Components: comp})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.1f s", time.Since(start).Seconds())
	o := HunyuanVideo15Options{Prompt: c.Prompt, Frames: c.Frames, Steps: c.Steps, Noise: f("noise")}
	if c.Image != "" {
		imf, err := os.Open(c.Image)
		if err != nil {
			t.Fatal(err)
		}
		img, _, err := image.Decode(imf)
		imf.Close()
		if err != nil {
			t.Fatal(err)
		}
		o.Image = img
	} else {
		o.Width, o.Height = c.W, c.H
	}
	// The reference's trajectory: x_0 the noise, x_{i+1} after step i.
	traj := func(i int) []float32 {
		if i == 0 {
			return f("noise")
		}
		return f("step" + strconv.Itoa(i-1))
	}
	var last []float32
	var first, lastAt time.Time
	o.OnStep = func(i int, v []float32) {
		if i == 0 {
			first = time.Now()
		}
		lastAt = time.Now()
		last = append(last[:0], v...)
		x := traj(i)
		want := f("step" + strconv.Itoa(i))
		name := "step " + strconv.Itoa(i+1)
		if !force {
			t.Logf("%s: latents %.3g from the BF16 run", name, relRMS(v, want))
		} else {
			d := make([]float32, len(v))
			for j := range v {
				d[j] = v[j] - x[j]
			}
			delta := func(w []float32) []float32 {
				out := make([]float32, len(w))
				for j := range w {
					out[j] = w[j] - x[j]
				}
				return out
			}
			if f32 {
				if _, ok := ref["f32_step"+strconv.Itoa(i)]; ok {
					rel(name+" update, teacher-forced F32, vs diffusers F32", d, delta(f("f32_step"+strconv.Itoa(i))), 1e-2)
					t.Logf("%s: diffusers BF16 update is %.3g from its F32 one", name,
						relRMS(delta(want), delta(f("f32_step"+strconv.Itoa(i)))))
				}
			} else {
				rel(name+" update, teacher-forced BF16, vs diffusers BF16", d, delta(want), 0.1)
			}
			copy(v, want)
		}
	}
	gen := time.Now()
	r, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("generated in %.1f s (%.2f s a step, steps 2..%d)", time.Since(gen).Seconds(),
		lastAt.Sub(first).Seconds()/float64(max(c.Steps-1, 1)), c.Steps)
	if r.Width != c.W || r.Height != c.H {
		t.Fatalf("size %dx%d, want %dx%d", r.Width, r.Height, c.W, c.H)
	}
	ids := make([]int32, 0)
	for _, x := range f("ids") {
		ids = append(ids, int32(x))
	}
	if !slices.Equal(r.Embeds.IDs, ids) {
		t.Errorf("prompt ids differ: %d ids, want %d", len(r.Embeds.IDs), len(ids))
	}
	if _, ok := ref["glyph_ids"]; ok {
		var g []int64
		for _, x := range f("glyph_ids") {
			g = append(g, int64(x))
		}
		if !slices.Equal(r.Embeds.Glyph, g) {
			t.Errorf("glyph ids %v, want %v", r.Embeds.Glyph, g)
		}
	}
	text, _ := host(r.Embeds.Text)
	if f32 {
		rel("prompt states (F32)", text, f("text_f32"), 1e-3)
	} else {
		rel("prompt states (BF16)", text, f("text_bf16"), 5e-2)
		t.Logf("prompt states: Light BF16 %.3g from diffusers F32 (diffusers BF16: %.3g)",
			relRMS(text, f("text_f32")), relRMS(f("text_bf16"), f("text_f32")))
	}
	if _, ok := ref["text2"]; ok {
		g2, _ := host(r.Embeds.Text2)
		if f32 {
			rel("glyph states (F32)", g2, f("text2_f32"), 1e-3)
		} else {
			rel("glyph states (BF16)", g2, f("text2"), 5e-2)
		}
	}
	if c.Image != "" {
		im, _ := host(r.Embeds.Image)
		if f32 {
			rel("SigLIP states (F32)", im, f("image_f32"), 1e-3)
			rel("first-frame latent (F32 VAE)", r.Embeds.ImageLatent, f("image_latent_f32"), 1e-3)
		} else {
			rel("SigLIP states", im, f("image_bf16"), 5e-2)
			rel("first-frame latent", r.Embeds.ImageLatent, f("image_latent"), 5e-2)
		}
	}
	tag := ""
	if f32 {
		tag += "_f32"
	}
	if force {
		tag += "_forced"
	}
	if !force {
		if f32 {
			rel("final latents vs the F32 run", last, f("latents_f32"), 0.05)
		} else {
			rel("final latents vs the BF16 run", last, f("latents"), 0.15)
			// The F32 yardstick: Light's BF16 run within half the distance
			// of diffusers' own BF16 run from the F32 run.
			lf, df := relRMS(last, f("latents_f32")), relRMS(f("latents"), f("latents_f32"))
			t.Logf("final latents: Light BF16 %.3g from diffusers F32 (diffusers BF16: %.3g)", lf, df)
			if lf > df/2 {
				t.Errorf("final latents: Light BF16 %.3g from diffusers F32, over half diffusers' BF16 distance %.3g", lf, df)
			}
		}
	}
	// The frames, against the reference's decode of its own BF16 latents.
	fr, err := npy.ReadFile(filepath.Join(refDir, "frames.npy"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	want := tensor.MustSlice[float32](fr) // (F, H, W, 3)
	got, _ := host(r.Video)               // (1, 3, F, H, W)
	F, H, W := fr.Dim(0), fr.Dim(1), fr.Dim(2)
	if len(got) == len(want) {
		g := make([]float32, len(got))
		for fi := range F {
			for y := range H {
				for x := range W {
					for ch := range 3 {
						g[((fi*H+y)*W+x)*3+ch] = got[((ch*F+fi)*H+y)*W+x]
					}
				}
			}
		}
		t.Logf("frames: relative RMS %.3g from diffusers' frames", relRMS(g, want))
	}
	if err := SaveWanVideo(filepath.Join(refDir, "light"+tag+".mp4"), r.Video, 24); err != nil {
		t.Log(err)
	}
	if os.Getenv("LIGHT_HV15_DECODE") == "1" {
		// diffusers' BF16 final latents through Light's decoder.
		d, err := p.DecodeLatents(f("latents"), (c.Frames-1)/4+1, c.H/16, c.W/16)
		if err != nil {
			t.Fatal(err)
		}
		dv, _ := host(d)
		g := make([]float32, len(dv))
		for fi := range F {
			for y := range H {
				for x := range W {
					for ch := range 3 {
						g[((fi*H+y)*W+x)*3+ch] = dv[((ch*F+fi)*H+y)*W+x]
					}
				}
			}
		}
		rel("frames from diffusers' latents", g, want, 1e-2)
	}
}

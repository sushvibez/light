package diffusion

import (
	"encoding/json"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestHunyuanVideo15TinyPipeMatchesDiffusers runs the tiny HunyuanVideo 1.5
// pipelines of scripts/verify/ref_hunyuanvideo15_pipe.py: text to video
// with quoted glyph text, text to video with guidance 3, and image to video
// with a meanflow transformer at the pipeline's size for the image. The
// Qwen tokenizer is the cached Qwen-Image-Edit-2509 processor's.
func TestHunyuanVideo15TinyPipeMatchesDiffusers(t *testing.T) {
	const dir = "testdata/hunyuanvideo15-tiny-pipe"
	qtok, err := hub.Download("Qwen/Qwen-Image-Edit-2509", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skipf("qwen tokenizer: %v", err)
	}
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Frames, Steps int
		Cases         []struct {
			Name, Prompt  string
			Image         bool
			Guidance      float64
			Width, Height int
			TextTokens    int `json:"text_tokens"`
			GlyphTokens   int `json:"glyph_tokens"`
		}
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f := func(n string) []float32 { return tensor.MustSlice[float32](ref[n]) }
	imf, err := os.Open("testdata/edit-a.png")
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(imf)
	imf.Close()
	if err != nil {
		t.Fatal(err)
	}
	cmp := func(t *testing.T, what string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
		}
		worst, scale := 0.0, 0.0
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
			scale = math.Max(scale, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max |diff| %.3g (max |ref| %.3g)", what, worst, scale)
		if worst > tol*math.Max(1, scale) {
			t.Errorf("%s differs by %.3g", what, worst)
		}
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		t.Fatal(err)
	}
	comp := map[string]string{"tokenizer": filepath.Dir(qtok), "vae": filepath.Join(abs, "..", "..", "..", "models", "testdata", "hunyuanvideo15-tiny", "vae")}
	for _, s := range []string{"text_encoder", "text_encoder_2", "tokenizer_2", "image_encoder", "scheduler", "transformer"} {
		comp[s] = filepath.Join(abs, s)
	}
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	}
	for _, dev := range devs {
		for _, c := range meta.Cases {
			repo := dir
			cc := map[string]string{}
			for k, v := range comp {
				cc[k] = v
			}
			if c.Image {
				repo = dir + "/i2v"
				cc["transformer"] = filepath.Join(abs, "transformer_meanflow")
			}
			p, err := LoadHunyuanVideo15(repo, dev, HunyuanVideo15LoadOptions{Components: cc, TileSample: 64})
			if err != nil {
				t.Fatal(err)
			}
			o := HunyuanVideo15Options{Prompt: c.Prompt, Frames: meta.Frames, Steps: meta.Steps, Guidance: c.Guidance,
				Noise: f(c.Name + "_noise")}
			if c.Image {
				o.Image = img
			} else {
				o.Width, o.Height = c.Width, c.Height
			}
			r, err := p.Generate(o)
			if err != nil {
				t.Fatal(err)
			}
			name := dev.String() + " " + c.Name
			if r.Width != c.Width || r.Height != c.Height {
				t.Fatalf("%s: size %dx%d, want %dx%d", name, r.Width, r.Height, c.Width, c.Height)
			}
			e, _ := host(r.Embeds.Text)
			cmp(t, name+" prompt states", e, f(c.Name+"_text"), 1e-4)
			if c.GlyphTokens > 0 {
				if r.Embeds.Text2 == nil {
					t.Fatalf("%s: no glyph states", name)
				}
				g, _ := host(r.Embeds.Text2)
				cmp(t, name+" glyph states", g, f(c.Name+"_text2"), 1e-4)
			} else if r.Embeds.Text2 != nil {
				t.Errorf("%s: glyph states without quoted text", name)
			}
			cmp(t, name+" latents", r.Latents, f(c.Name+"_latents"), 2e-4)
			v, _ := host(r.Video)
			wv := append([]float32(nil), f(c.Name+"_video")...)
			for i, x := range wv {
				wv[i] = min(max((x+1)/2, 0), 1)
			}
			cmp(t, name+" video", v, wv, 5e-4)
		}
	}
}

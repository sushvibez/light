package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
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

// TestKandinsky6TinyPipeMatchesDiffusers runs the tiny Kandinsky 6
// pipeline of scripts/verify/ref_kandinsky6_pipe.py: text-to-video with
// audio, and image-to-video with audio and guidance 2. Tokenizers: the
// cached Qwen-Image-Edit-2509 processor and openai/clip-vit-large-patch14.
func TestKandinsky6TinyPipeMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/kandinsky6-tiny-pipe")
	qtok, err := hub.Download("Qwen/Qwen-Image-Edit-2509", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skipf("qwen tokenizer: %v", err)
	}
	cv, err := hub.Download("openai/clip-vit-large-patch14", "main", "vocab.json")
	if err == nil {
		_, err = hub.Download("openai/clip-vit-large-patch14", "main", "merges.txt")
	}
	if err != nil {
		t.Skipf("clip tokenizer: %v", err)
	}
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Prompt               string
		Steps, Width, Height int
		Frames               int
		Cases                []struct {
			Name     string
			Image    bool
			Guidance float64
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
		worst := 0.0
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: max |diff| %.3g", what, worst)
		if worst > tol {
			t.Errorf("%s differs by %.3g", what, worst)
		}
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		p, err := LoadKandinsky6(dir, dev, Kandinsky6LoadOptions{Components: map[string]string{
			"text_encoder": testfix.Path("testdata/qwenimage-edit-tiny-pipe/text_encoder"),
			"tokenizer":    filepath.Dir(qtok),
			"tokenizer_2":  filepath.Dir(cv),
		}})
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range meta.Cases {
			o := Kandinsky6Options{Prompt: meta.Prompt, Width: meta.Width, Height: meta.Height, Frames: meta.Frames,
				Steps: meta.Steps, Guidance: c.Guidance, Noise: f(c.Name + "_noise"), AudioNoise: f(c.Name + "_anoise")}
			if c.Image {
				o.Image = img
			}
			var last, lastA []float32
			o.OnStep = func(i int, v, a []float32) {
				last, lastA = append([]float32(nil), v...), append([]float32(nil), a...)
			}
			r, err := p.Generate(o)
			if err != nil {
				t.Fatal(err)
			}
			name := dev.String() + " " + c.Name
			if c.Name == "t2v" {
				e, _ := host(r.Embeds)
				cmp(t, name+" embeds", e, f("embeds"), 1e-4)
				pl, _ := host(r.Pooled)
				cmp(t, name+" pooled", pl, f("pooled"), 1e-4)
			}
			cmp(t, name+" latents", last, f(c.Name+"_latents"), 2e-4)
			cmp(t, name+" audio latents", lastA, f(c.Name+"_alatents"), 2e-4)
			v, _ := host(r.Video)
			wv := append([]float32(nil), f(c.Name+"_video")...) // the decoder's [-1, 1] to the result's [0, 1]
			for i, x := range wv {
				wv[i] = min(max((x+1)/2, 0), 1)
			}
			cmp(t, name+" video", v, wv, 5e-4)
			cmp(t, name+" waveform", r.Audio, f(c.Name+"_wav"), 5e-4)
		}
	}
}

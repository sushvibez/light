package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	_ "image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestStableVITONTinyMatchesReference runs a tiny StableVITON (random
// weights in the checkpoint's ldm key names, F16) against StableVITON's own
// classes (scripts/verify/ref_stableviton.py) on CPU and WebGPU: the
// garment's image context, the agnostic / mask / DensePose condition, the
// garment and person latents, the start latent, the first noise
// prediction, the final latent and the image, for 5 PLMS steps at guidance
// 1 (inference.py) and 2 steps at guidance 3.
func TestStableVITONTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("../diffusion/testdata/stableviton-tiny/")
	raw, err := os.ReadFile(dir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg struct {
		Width, Height int
		Cases         map[string]struct {
			Steps    int
			Guidance float32
		}
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	load := func(n string) image.Image {
		f, err := os.Open(dir + n)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		im, _, err := image.Decode(f)
		if err != nil {
			t.Fatal(err)
		}
		return im
	}
	person, agn, dp, garment, mimg := load("person.png"), load("agnostic.png"), load("densepose.png"), load("garment.png"), load("mask.png")
	b := mimg.Bounds()
	mask := make([]bool, b.Dx()*b.Dy())
	for y := range b.Dy() {
		for x := range b.Dx() {
			r, _, _, _ := mimg.At(b.Min.X+x, b.Min.Y+y).RGBA()
			mask[y*b.Dx()+x] = r>>8 >= 128
		}
	}
	cmp := func(t *testing.T, name string, x *tensor.Tensor, want []float32, tol float64) {
		t.Helper()
		got, err := svHost(x)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		var worst, scale float64
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
			scale = math.Max(scale, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max |diff| %.2g of values up to %.3g", name, worst, scale)
		if worst > tol*math.Max(scale, 1) {
			t.Errorf("%s: max |diff| %g", name, worst)
		}
	}
	want := func(name string) []float32 { return tensor.MustSlice[float32](ref[name]) }
	for _, dev := range testDevices() {
		m, err := LoadStableVITON(StableVITONLoadOptions{Path: dir + "model.safetensors"}, dev)
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"a", "b"} {
			c := cfg.Cases[name]
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				var eps0 *tensor.Tensor
				res, err := m.Generate(StableVITONOptions{Person: person, Agnostic: agn, Mask: mask, DensePose: dp, Garment: garment,
					Width: cfg.Width, Height: cfg.Height, Steps: c.Steps, Guidance: c.Guidance, Noise: want(name + "_noise"),
					OnEps: func(e *tensor.Tensor) { eps0 = e }})
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, "image context", res.Context, want("context"), 1e-4)
				cmp(t, "first stage condition", res.FirstStageCond, want("first_stage_cond"), 1e-4)
				cmp(t, "garment latent", res.Hint, want("hint"), 1e-4)
				cmp(t, "person latent", res.PersonLatent, want("person_latent"), 1e-4)
				cmp(t, "start latent", res.Start, want(name+"_xt"), 1e-4)
				cmp(t, "first eps", eps0, want(name+"_eps0"), 1e-4)
				cmp(t, "latent", res.Latent, want(name+"_latent"), 2e-4)
				// The reference image is (1, 3, H, W); Light's (H, W, 3).
				H, W := cfg.Height, cfg.Width
				img := want(name + "_image")
				hwc := make([]float32, len(img))
				for ch := range 3 {
					for i := range H * W {
						hwc[3*i+ch] = img[ch*H*W+i]
					}
				}
				cmp(t, "image", res.Image, hwc, 2e-4)
			})
		}
	}
}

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
	"github.com/sushvibez/light/tensor"
)

// TestLeffaTinyMatchesReference runs a tiny Leffa (two three-level UNets
// and a VAE with random weights, read from a torch.save'd LeffaModel state
// dict) on a person, garment, mask and DensePose map for 3 DDPM steps at
// guidance 2.5, with the reference UNet at every step and once
// (ref_acceleration), against scripts/verify/ref_leffa.py (Leffa's own
// LeffaModel and LeffaPipeline): the two latents, the first guided noise
// prediction and the image.
func TestLeffaTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("../diffusion/testdata/leffa-tiny/")
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	type run struct {
		Steps        int
		Guidance     float32
		RefAccel     bool `json:"ref_acceleration"`
		Timesteps    []int
		Init         []float32
		InitShape    []int `json:"init_shape"`
		Noises       [][]float32
		MaskedLatent []float32 `json:"masked_latent"`
		RefLatent    []float32 `json:"ref_latent"`
		Eps0         []float32 `json:"eps0"`
		Image        []float32
		ImageShape   []int `json:"image_shape"`
	}
	var ref struct {
		Width, Height int
		Runs          []run
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	load := func(n string) image.Image {
		f, err := os.Open(dir + n + ".png")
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
	person, garment, mimg, dp := load("person"), load("garment"), load("mask"), load("densepose")
	b := mimg.Bounds()
	mask := make([]bool, b.Dx()*b.Dy())
	for y := range b.Dy() {
		for x := range b.Dx() {
			r, _, _, _ := mimg.At(x, y).RGBA()
			mask[y*b.Dx()+x] = r>>8 >= 128
		}
	}
	cmp := func(t *testing.T, name string, x *tensor.Tensor, want []float32, tol float64) {
		t.Helper()
		c, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[float32](c)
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
	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			l, err := LoadLeffa(LeffaLoadOptions{Repo: dir}, dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, r := range ref.Runs {
				name := "every step"
				if r.RefAccel {
					name = "once"
				}
				t.Run(name, func(t *testing.T) {
					init, err := tensor.New(r.Init, r.InitShape, dev)
					if err != nil {
						t.Fatal(err)
					}
					var eps0 *tensor.Tensor
					res, err := l.Generate(LeffaOptions{Person: person, Garment: garment, Mask: mask, DensePose: dp,
						Width: ref.Width, Height: ref.Height, Steps: r.Steps, Guidance: r.Guidance, RefOnce: r.RefAccel,
						Init: init, Noises: r.Noises, OnEps: func(e *tensor.Tensor) { eps0 = e }})
					if err != nil {
						t.Fatal(err)
					}
					cmp(t, "masked person latent", res.MaskedLatent, r.MaskedLatent, 1e-4)
					cmp(t, "garment latent", res.Garment, r.RefLatent, 1e-4)
					cmp(t, "first guided eps", eps0, r.Eps0, 1e-4)
					// The reference image is (3, H, W); Light's (H, W, 3).
					H, W := r.ImageShape[1], r.ImageShape[2]
					want := make([]float32, len(r.Image))
					for ch := range 3 {
						for i := range H * W {
							want[3*i+ch] = r.Image[ch*H*W+i]
						}
					}
					cmp(t, "image", res.Image, want, 2e-4)
				})
			}
		})
	}
}

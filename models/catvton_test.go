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

// TestCatVTONTinyMatchesReference runs the tiny CatVTON (SD 1.5 inpainting
// UNet with perturbed attn1 weights, no cross-attention) on a person, mask
// and garment for 3 DDIM steps at eta 1 and guidance 2.5 against
// scripts/verify/ref_catvton.py: the two latents, the first guided noise
// prediction and the image.
func TestCatVTONTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("../diffusion/testdata/catvton-tiny.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Width, Height, Steps int
		Guidance             float32
		Eta                  float64
		Timesteps            []int
		Init                 []float32
		InitShape            []int `json:"init_shape"`
		Noises               [][]float32
		MaskedLatent         []float32 `json:"masked_latent"`
		ConditionLatent      []float32 `json:"condition_latent"`
		Eps0                 []float32 `json:"eps0"`
		Image                []float32
		ImageShape           []int `json:"image_shape"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	load := func(n string) image.Image {
		f, err := os.Open(testfix.Path("../diffusion/testdata/" + n))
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
	person, garment, mimg := load("catvton-person.png"), load("catvton-garment.png"), load("catvton-mask.png")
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
			c, err := LoadCatVTON(CatVTONLoadOptions{Base: testfix.Path("../diffusion/testdata/catvton-tiny/base"),
				Attention: testfix.Path("../diffusion/testdata/catvton-tiny"), VAE: testfix.Path("../diffusion/testdata/catvton-tiny/base"), VAESub: "vae"}, dev)
			if err != nil {
				t.Fatal(err)
			}
			init, err := tensor.New(ref.Init, ref.InitShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			var eps0 *tensor.Tensor
			res, err := c.Generate(CatVTONOptions{Person: person, Garment: garment, Mask: mask, Width: ref.Width, Height: ref.Height,
				Steps: ref.Steps, Guidance: ref.Guidance, Eta: ref.Eta, Init: init, Noises: ref.Noises,
				OnEps: func(e *tensor.Tensor) { eps0 = e }})
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "masked person latent", res.MaskedLatent, ref.MaskedLatent, 1e-4)
			cmp(t, "garment latent", res.Garment, ref.ConditionLatent, 1e-4)
			cmp(t, "first guided eps", eps0, ref.Eps0, 1e-4)
			// The reference image is (3, H, W); Light's (H, W, 3).
			H, W := ref.ImageShape[1], ref.ImageShape[2]
			want := make([]float32, len(ref.Image))
			for ch := range 3 {
				for i := range H * W {
					want[3*i+ch] = ref.Image[ch*H*W+i]
				}
			}
			cmp(t, "image", res.Image, want, 2e-4)
		})
	}
}

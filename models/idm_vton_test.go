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

// TestIDMVTONTinyMatchesReference runs a tiny IDM-VTON (IDM-VTON's own
// try-on and garment UNets, Resampler and IP processors with random small
// weights; models/testdata/sdxl-tiny-pipe's text encoders and VAE) on the
// CatVTON test's person, mask and garment and a pose map for 3 DDPM steps at
// guidance 2, 48 x 64, against scripts/verify/ref_idm_vton.py: the prompt
// embeddings, the three latents, CLIP's penultimate states and the
// Resampler's tokens, the first step's garment features and guided noise
// prediction, and the image. CPU and WebGPU.
func TestIDMVTONTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("../diffusion/testdata/idm-vton-tiny.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Width, Height, Steps int
		Guidance             float32
		Description          string
		Negative             string
		Timesteps            []int
		Init                 []float32
		Noises               [][]float32
		PromptEmbeds         []float32 `json:"prompt_embeds"`
		ClothEmbeds          []float32 `json:"cloth_embeds"`
		MaskedLatent         []float32 `json:"masked_latent"`
		PoseLatent           []float32 `json:"pose_latent"`
		ClothLatent          []float32 `json:"cloth_latent"`
		ClipHidden           []float32 `json:"clip_hidden"`
		IPTokens             []float32 `json:"ip_tokens"`
		Features             int
		FeatureFirst         []float32 `json:"feature_first"`
		FeatureLast          []float32 `json:"feature_last"`
		Eps0                 []float32 `json:"eps0"`
		Image                []float32
		ImageShape           []int `json:"image_shape"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	if got := newIDMDDPM(ref.Steps).Timesteps; len(got) != len(ref.Timesteps) || got[0] != ref.Timesteps[0] || got[len(got)-1] != ref.Timesteps[len(got)-1] {
		t.Fatalf("timesteps %v, want %v", got, ref.Timesteps)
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
	person, garment, pose, mimg := load("catvton-person.png"), load("catvton-garment.png"), load("idm-vton-pose.png"), load("catvton-mask.png")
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
		if c, err = c.Contiguous(); err != nil {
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
			m, err := LoadIDMVTON(IDMVTONLoadOptions{Repo: testfix.Path("../diffusion/testdata/idm-vton-tiny"), Base: testfix.Path("testdata/sdxl-tiny-pipe")}, dev)
			if err != nil {
				t.Fatal(err)
			}
			if len(m.tryon) != ref.Features {
				t.Fatalf("%d transformer blocks, want %d", len(m.tryon), ref.Features)
			}
			c, err := m.SDXL.Encode("model is wearing "+ref.Description, ref.Width, ref.Height, dev)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "prompt embeds", c.Ctx, ref.PromptEmbeds, 1e-4)
			cc, err := m.SDXL.Encode("a photo of "+ref.Description, ref.Width, ref.Height, dev)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "garment prompt embeds", cc.Ctx, ref.ClothEmbeds, 1e-4)
			init, err := tensor.New(ref.Init, []int{1, 4, ref.Height / m.SDXL.LatentScale, ref.Width / m.SDXL.LatentScale}, dev)
			if err != nil {
				t.Fatal(err)
			}
			var eps0 *tensor.Tensor
			var feats []*tensor.Tensor
			res, err := m.Generate(IDMVTONOptions{Person: person, Garment: garment, Pose: pose, Mask: mask,
				Description: ref.Description, Negative: ref.Negative, Width: ref.Width, Height: ref.Height,
				Steps: ref.Steps, Guidance: ref.Guidance, Init: init, Noises: ref.Noises,
				OnEps: func(e *tensor.Tensor) { eps0 = e }, OnFeatures: func(f []*tensor.Tensor) { feats = f }})
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "masked person latent", res.MaskedLatent, ref.MaskedLatent, 1e-4)
			cmp(t, "pose latent", res.PoseLatent, ref.PoseLatent, 1e-4)
			cmp(t, "garment latent", res.GarmentLatent, ref.ClothLatent, 1e-4)
			cmp(t, "CLIP penultimate states", res.ImageHidden, ref.ClipHidden, 1e-4)
			cmp(t, "IP tokens", res.IPTokens, ref.IPTokens, 1e-4)
			if len(feats) != ref.Features {
				t.Fatalf("%d garment features, want %d", len(feats), ref.Features)
			}
			cmp(t, "first garment feature", feats[0], ref.FeatureFirst, 1e-4)
			cmp(t, "last garment feature", feats[len(feats)-1], ref.FeatureLast, 1e-4)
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

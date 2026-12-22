package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"image/color"
	_ "image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// TestFitDiTTinyMatchesReference runs a tiny FitDiT (FitDiT's own classes
// with random weights, scripts/verify/ref_fitdit.py) on a 64 x 96 person,
// garment, mask and pose image for 3 steps at guidance 2 from explicit
// latents: the garment's image embeddings, the masked-person and mask
// latents, the pose tokens, the garment DiT's keys and values, the first
// guided velocity, the final latents and the image. CPU and WebGPU.
func TestFitDiTTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/fitdit-tiny/")
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Width, Height, Steps int
		Guidance             float32
		Sigmas               []float32
		Init                 []float32
		InitShape            []int `json:"init_shape"`
		Pooled               []float32
		MaskedLatent         []float32 `json:"masked_latent"`
		MaskLatent           []float32 `json:"mask_latent"`
		PoseFea              []float32 `json:"pose_fea"`
		RefKey0              []float32 `json:"ref_key0"`
		RefValue1            []float32 `json:"ref_value1"`
		Eps0                 []float32 `json:"eps0"`
		Latents              []float32
		Image                []float32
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
	person, garment, pose, mimg := load("person"), load("garment"), load("pose"), load("mask")
	W, H := ref.Width, ref.Height
	mask := make([]float32, W*H)
	mb := mimg.Bounds()
	for y := range H {
		for x := range W {
			mask[y*W+x] = float32(color.GrayModel.Convert(mimg.At(mb.Min.X+x, mb.Min.Y+y)).(color.Gray).Y) / 255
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
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadFitDiT(dir, dev, FitDiTLoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			init, err := tensor.New(ref.Init, ref.InitShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			var eps0 *tensor.Tensor
			res, err := p.Generate(FitDiTOptions{Person: person, Garment: garment, Pose: pose, Mask: mask,
				Width: W, Height: H, Steps: ref.Steps, Guidance: ref.Guidance, Latents: init,
				OnEps: func(e *tensor.Tensor) { eps0 = e }})
			if err != nil {
				t.Fatal(err)
			}
			for i, s := range ref.Sigmas {
				if math.Abs(float64(res.Sigmas[i]-s)) > 1e-6 {
					t.Errorf("sigma %d: %g, want %g", i, res.Sigmas[i], s)
				}
			}
			// The reference's pooled rows are [zeros; embeddings].
			cmp(t, "garment image embeddings", res.Pooled, ref.Pooled[len(ref.Pooled)/2:], 1e-4)
			cmp(t, "masked person latent", res.MaskedLatent, ref.MaskedLatent, 1e-4)
			cmp(t, "mask latent", res.MaskLatent, ref.MaskLatent, 1e-6)
			cmp(t, "pose tokens", res.PoseTokens, ref.PoseFea, 1e-4)
			cmp(t, "garment keys, block 0", res.GarmentKV[0].K, ref.RefKey0, 1e-4)
			cmp(t, "garment values, block 1", res.GarmentKV[1].V, ref.RefValue1, 1e-4)
			cmp(t, "first guided velocity", eps0, ref.Eps0, 1e-4)
			cmp(t, "final latents", res.Latents, ref.Latents, 1e-4)
			cmp(t, "image", res.Image, ref.Image, 2e-4)
		})
	}
}

package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// OmniTry (scripts/verify/ref_omnitry.py: OmniTry's own transformer,
// attention processor and FluxFillPipeline on the tiny Fill pipeline, a
// random vtryon_lora / garment_lora pair): the garment canvas, the first
// step's two velocities and the person's image, on the CPU and WebGPU.
func TestOmniTryTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/omnitry-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt               string
		Width, Height, Steps int
		MaxSeqLen            int `json:"max_seq_len"`
		Guidance             float32
		Noise                []float32 `json:"noise"`
		NoiseShape           []int     `json:"noise_shape"`
		VPerson              []float32 `json:"v_person"`
		VGarment             []float32 `json:"v_garment"`
		Image                []float32 `json:"image"`
		GarmentPadded        []float32 `json:"garment_padded"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/omnitry-garment.png")
	if err != nil {
		t.Fatal(err)
	}
	garment, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	cmp := func(t *testing.T, name string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md := 0.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: max diff %.3g over %d values", name, md, len(got))
		if md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	person := OmniTryPerson(refPNG(t))
	if b := person.Bounds(); b.Dx() != ref.Width || b.Dy() != ref.Height {
		t.Fatalf("person %v", b)
	}
	canvas := OmniTryCanvas(garment, ref.Width, ref.Height)
	rgb, _, _ := models.ImageRGB(canvas)
	px := make([]float32, len(rgb))
	n := ref.Width * ref.Height
	for i := range n {
		for c := range 3 {
			px[c*n+i] = float32(rgb[3*i+c]) / 255
		}
	}
	cmp(t, "garment canvas", px, ref.GarmentPadded, 1e-6)

	base := testfix.Path("testdata/flux-tiny-pipe/")
	comps := map[string]string{"text_encoder": base + "text_encoder", "text_encoder_2": base + "text_encoder_2",
		"tokenizer": base + "tokenizer", "tokenizer_2": base + "tokenizer_2"}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	half := len(ref.Noise) / 2
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadFluxOpts(testfix.Path("testdata/flux-fill-tiny-pipe"), dev, FluxLoadOptions{Components: comps, PairLoRA: "testdata/omnitry-tiny-lora.safetensors"})
			if err != nil {
				t.Fatal(err)
			}
			pn, err := tensor.New(ref.Noise[:half], ref.NoiseShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			gn, err := tensor.New(ref.Noise[half:], ref.NoiseShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			step := 0
			res, err := p.Generate(FluxOptions{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height, Steps: ref.Steps,
				Guidance: ref.Guidance, MaxSeqLen: ref.MaxSeqLen, Noise: pn, GarmentNoise: gn, Garment: canvas,
				Img2Img: Img2Img{Image: person},
				OnStep: func(i int, x, v *tensor.Tensor) {
					if step++; i == 0 {
						c, err := v.To(device.CPU())
						if err != nil {
							t.Fatal(err)
						}
						cmp(t, "person velocity (step 0)", tensor.MustSlice[float32](c), ref.VPerson, 1e-4)
					}
				}})
			if err != nil {
				t.Fatal(err)
			}
			img, err := res.Image.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "person image", tensor.MustSlice[float32](img), ref.Image, 1e-4)
		})
	}
}

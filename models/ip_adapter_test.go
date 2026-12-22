package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// IP-Adapter on the tiny SD 1.5 and SDXL pipelines against diffusers'
// load_ip_adapter (scripts/verify/ref_ip_adapter.py, 48 x 32, 4 DDIM steps,
// guidance 5, sd-edit-init.png as the image prompt): the processed pixels,
// CLIP image embeds and projected tokens, and the images at IP scale 0.6
// and 1.0; afterwards the UNet runs without the adapter again. CPU and
// WebGPU.
func TestIPAdapterTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/ip-adapter.json")
	if err != nil {
		t.Fatal(err)
	}
	type run struct {
		Noise  []float32            `json:"noise"`
		Images map[string][]float32 `json:"images"`
		Pixels []float32            `json:"pixels"`
		Embeds []float32            `json:"image_embeds"`
		Tokens []float32            `json:"tokens"`
	}
	var ref struct {
		Width, Height, Steps int
		Guidance             float32
		Prompt               string
		SD15                 run `json:"sd15"`
		SDXL                 run `json:"sdxl"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/sd-edit-init.png")
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	W, H := ref.Width, ref.Height
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	diff := func(t *testing.T, name string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md := 0.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: max diff %.3g over %d values", name, md, len(want))
		if md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	host := func(x *tensor.Tensor) []float32 {
		x, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](x)
	}
	chw := func(hwc *tensor.Tensor) []float32 {
		got := host(hwc)
		out := make([]float32, len(got))
		for c := range 3 {
			for i := range H * W {
				out[c*H*W+i] = got[i*3+c]
			}
		}
		return out
	}
	for _, dev := range devs {
		for _, kind := range []string{"sd15", "sdxl"} {
			t.Run(kind+"/"+dev.String(), func(t *testing.T) {
				r := ref.SD15
				var gen func(SDGenerateOpts) (*tensor.Tensor, error)
				var unet *SDUNet
				if kind == "sdxl" {
					r = ref.SDXL
					sd, err := LoadSDXLFromHF(testfix.Path("testdata/sdxl-tiny-pipe"), dtype.F32, dev)
					if err != nil {
						t.Fatal(err)
					}
					gen, unet = func(o SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(o, dev) }, sd.UNet
				} else {
					sd, err := LoadSD15FromHFWithDType(testfix.Path("testdata/sd-tiny-pipe"), dtype.F32, dev)
					if err != nil {
						t.Fatal(err)
					}
					gen, unet = func(o SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(o, dev) }, sd.UNet
				}
				ad, err := LoadIPAdapter(testfix.Path("testdata/ip-adapter-tiny/"+kind+".safetensors"), "testdata/ip-adapter-tiny/image_encoder", dev)
				if err != nil {
					t.Fatal(err)
				}
				px, err := PreprocessImage(img, ad.Proc)
				if err != nil {
					t.Fatal(err)
				}
				diff(t, "pixels", px.Pixels, r.Pixels, 1e-5)
				pt, _ := tensor.New(px.Pixels, []int{1, 3, px.H, px.W}, dev)
				emb, err := ad.Encoder.ImageEmbeds(pt)
				if err != nil {
					t.Fatal(err)
				}
				diff(t, "image embeds", host(emb), r.Embeds, 1e-5)
				pos, _, err := ad.ImageTokens(img)
				if err != nil {
					t.Fatal(err)
				}
				diff(t, "tokens", host(pos), r.Tokens, 1e-5)
				noise, err := tensor.New(r.Noise, []int{1, 4, H / 2, W / 2}, dev)
				if err != nil {
					t.Fatal(err)
				}
				o := DefaultSDGenerateOpts(ref.Prompt)
				o.Width, o.Height, o.NumInference, o.GuidanceScale, o.Noise = W, H, ref.Steps, ref.Guidance, noise
				o.IPAdapter, o.IPImage = ad, img
				for _, sc := range []string{"0.6", "1.0"} {
					o.IPScale = map[string]float32{"0.6": 0.6, "1.0": 1}[sc]
					out, err := gen(o)
					if err != nil {
						t.Fatal(err)
					}
					diff(t, "image at scale "+sc, chw(out), r.Images[sc], 1e-4)
				}
				if unet.ip != nil || unet.crossBlocks()[0].ip != nil {
					t.Error("the adapter stayed attached after Generate")
				}
				o.SeparateCFG = true // batch-1 forwards: the tokens per half
				out, err := gen(o)
				if err != nil {
					t.Fatal(err)
				}
				diff(t, "image at scale 1.0, separate CFG", chw(out), r.Images["1.0"], 1e-4)
			})
		}
	}
}

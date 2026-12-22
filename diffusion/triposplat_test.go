package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TripoSplat's preprocessing and image conditioning on tiny encoders
// (scripts/verify/ref_triposplat.py): preprocess_image of an RGBA object at
// a 64 px canvas against Pillow (Lanczos resampling differs slightly), and
// encode_image's DINOv3 / FLUX.2 VAE tokens for the same pixels and VAE
// noise, the encoders loaded from single files in the released layouts
// (BF16 DINOv3 in transformers' names, the VAE in diffusers').
func TestTripoSplatConditioningMatchesUpstream(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/triposplat-pipe.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Size                            int
		Pixels, Eps, Feature1, Feature2 []float32
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(testfix.Path("testdata/triposplat-pipe/object.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	px, _, err := idolPreprocess(img, ref.Size, 1.2, nil)
	if err != nil {
		t.Fatal(err)
	}
	var sum, mx float64
	for i := range px {
		d := math.Abs(float64(px[i] - ref.Pixels[i]))
		sum += d
		mx = math.Max(mx, d)
	}
	t.Logf("preprocess: mean |diff| %.4f, max %.4f (of 1)", sum/float64(len(px)), mx)
	if sum/float64(len(px)) > 0.01 || mx > 0.25 {
		t.Errorf("preprocessed image differs: mean %.4f, max %.4f", sum/float64(len(px)), mx)
	}

	dcfg := models.TripoSplatDINOv3
	dcfg.HiddenSize, dcfg.NumLayers, dcfg.NumHeads, dcfg.IntermediateSize = 64, 2, 2, 96
	vcfg := models.VAEDecoderConfig{LatentChannels: 32, BlockOut: []int{32, 64, 64, 64}, LayersPerBlock: 2, PostQuantConv: true}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			p := &IdolPipeline{Dev: dev}
			if p.DINO, err = models.LoadDINOv3Files([]string{testfix.Path("testdata/triposplat-pipe/dinov3.safetensors")}, dcfg, dev); err != nil {
				t.Fatal(err)
			}
			if p.VAE, err = models.LoadFluxVAEEncoderFile(testfix.Path("testdata/triposplat-pipe/vae.safetensors"), vcfg, models.TripoSplatVAEBNEps, dev); err != nil {
				t.Fatal(err)
			}
			f1, f2, err := p.Condition(ref.Pixels, ref.Size, ref.Eps)
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range []struct {
				name string
				x    *tensor.Tensor
				want []float32
			}{{"feature1 (DINOv3)", f1, ref.Feature1}, {"feature2 (FLUX.2 VAE)", f2, ref.Feature2}} {
				h, _ := c.x.To(device.CPU())
				got := tensor.MustSlice[float32](h)
				if len(got) != len(c.want) {
					t.Fatalf("%s: %d values, want %d", c.name, len(got), len(c.want))
				}
				md, mr := 0.0, 0.0
				for i := range got {
					md = math.Max(md, math.Abs(float64(got[i]-c.want[i])))
					mr = math.Max(mr, math.Abs(float64(c.want[i])))
				}
				t.Logf("%s: max diff %.3g (max |ref| %.3g)", c.name, md, mr)
				if md > 1e-5*math.Max(1, mr) {
					t.Errorf("%s differs by %.3g", c.name, md)
				}
			}
		})
	}
}

// TestTripoSplatGaussianCount checks upstream's count validation.
func TestTripoSplatGaussianCount(t *testing.T) {
	for _, c := range []struct{ in, want int }{{0, 262144}, {32768, 32768}, {100000, 100000}, {100015, 100000},
		{100016, 100032}, {100048, 100032}, {262144, 262144}} {
		got, err := TripoSplatGaussianCount(c.in)
		if err != nil || got != c.want {
			t.Errorf("%d: %d, %v; want %d", c.in, got, err, c.want)
		}
	}
	for _, n := range []int{32767, 262145, 1 << 20} {
		if _, err := TripoSplatGaussianCount(n); err == nil {
			t.Errorf("%d: no error", n)
		}
	}
}
